// The functions of every language, then the parts that the products read.
import type { Controller, ControllerFunctions, Metric } from './host.js';
import type { OnnxNeuralInput, OnnxNeuralOrt } from './onnx-neural.js';
import type { CalibrateOptions, Given, Model, Predictions, Results, RetrainOptions, RobustnessOptions, Several, Table } from './results.js';

export { Results, Models, Model, Predictions, Table, open_results, predictions } from './results.js';
export type {
  AddOptions, Averaging, CalibrateOptions, ChartOptions, Column, CompareOptions, Condition, ConsensusOptions, Each, Given, Limits, ModelConditions, Partition, PredictOptions,
  PredictionsChoice, PredictionsOptions, RetrainOptions, RobustnessOptions, ScoreUnit, Several, SummaryOptions, Target, Values, Written,
} from './results.js';
export type { Metric, MetricFunction, MetricRows } from './host.js';

export type Numbers = readonly number[] | Float32Array | Float64Array;
/** The rows of a matrix. `NaN` and `null` are missing values. */
export type Matrix = readonly (Numbers | readonly (number | null | bigint)[])[] | { data: Numbers; rows: number; cols: number; columns?: Names };
type TargetColumn = Numbers | readonly (string | boolean | number | null)[];
export type Targets = TargetColumn | readonly TargetColumn[] | Matrix | Record<string, TargetColumn>;
export type Names = readonly (string | number | bigint)[];
export type Metadata = Record<string, readonly (string | number | boolean | null | undefined)[]>;
/** An answer of Core, with the names of docs/. `native_json` gives its exact text. */
export type Answer = Record<string, any>;

/** `repetition` is the number of its cross-validation, from 0, when there are several. */
export interface Fold { fold_id: string; train_sample_ids: readonly string[]; validation_sample_ids: readonly string[]; metadata?: { repetition?: number } }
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
  /** The written form of the dataset, as JSON text. Core makes it when it is asked for. */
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
/** How a run chooses its model. `metric` is the name of a score or a metric of yours. */
export interface Selection { metric?: string | Metric | Step; direction?: 'minimize' | 'maximize'; [option: string]: unknown }
export interface RunOptions {
  name?: string; session?: Session;
  /** The seed of the run. Core draws one and tells it in `random_state` of the results when there is none. */
  random_state?: number | bigint;
  refit?: unknown;
  selection?: Selection;
  tuning?: Tuning; n_jobs?: number;
  checkpoint?: string;
  /** Keep the results in the workspace. A page keeps them in memory. */
  save_artifacts?: boolean;
  workspace_path?: string; save_charts?: boolean; results_path?: string; test_data?: Data;
  source_id?: string; prediction_names?: readonly string[];
  /** Receives each finished task. An error that it throws stops the run. */
  progress?: (task: Answer) => void;
  /** `default` keeps the predictions of the folds and of the refits, `all` adds those of the training rows of each fold, and
   * `scores` keeps only those of the refitted models. */
  keep_predictions?: 'scores' | 'default' | 'all';
  /** `all` also keeps the fitted models of the folds of each refitted model, for the `predictor` of `predict`. */
  keep_models?: 'refits' | 'all';
}
/** A recipe with its options and its last model. */
export interface Session {
  model: Results | Model | undefined; readonly pipeline: Recipe | undefined; readonly options: RunOptions | undefined;
  /** Train the recipe. An option given here goes before the one of the session. */
  run(dataset: Data | readonly Data[], options?: RunOptions): Promise<Results>;
}
/** Results, one model, a session, or the path or the bytes of a `.n4a` file. */
export type ModelSource = Results | Model | Session | string | Uint8Array;
/** Train a recipe on a dataset: cross-validation, choice, and the final model. Lists of recipes or of datasets give every pair, ranked
 * together. */
export function run(pipeline: Recipe | readonly Recipe[], dataset: Data | readonly Data[], options?: RunOptions): Promise<Results>;
export function session(pipeline?: Recipe, options?: RunOptions): Session;
/** Which rows were predicted, when their names alone do not say it. Give it back as it is. */
export interface RowIdentity { dataset: unknown; numbered_rows: string[] }
/** Rows for an existing network, see the README. */
export interface OnnxNeuralRows extends Omit<OnnxNeuralInput, 'values' | 'shape'> {
  profile: 'onnx-neural-regression@1';
  X: readonly (readonly number[])[];
}
export function predict(model: Uint8Array, data: OnnxNeuralRows, options: { ort: OnnxNeuralOrt }): Promise<Predictions>;
/** Predict new rows. A dataset with measured values gives the scores too. `predictor` is `refit`, `average`, `weighted_average` or a fold. */
export function predict<D extends Data>(model: ModelSource, data: D extends { profile: 'onnx-neural-regression@1' } ? never : D,
  options?: { sample_ids?: Names; predictor?: string }): Promise<Predictions>;
/** The rows of some samples after the fitted steps of `node`. */
export interface RowTable extends Answer { sample_ids: string[]; values: number[][] }
export function transform(model: ModelSource, data: Data, step?: string, options?: { sample_ids?: Names }): Promise<RowTable[]>;
/** Train again on new data. A transfer gives a `Model`, and the other modes `Results`. */
export function retrain(source: ModelSource, data: Data, options: RetrainOptions & { mode: 'transfer' }): Promise<Model>;
export function retrain(source: ModelSource, data: Data, options?: RetrainOptions & { mode?: 'full' | 'model' }): Promise<Results>;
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
/** What a model file holds: `model`, which has no data of the laboratory, `results` with the samples and the predictions, `all`, a list of
 * parts, or a record of parts with their options, as `{ predictions: ['test'] }`. */
export type Contents = 'model' | 'results' | 'all' | readonly string[] | Record<string, unknown>;
declare function export_archive(model: ModelSource, path: string, options?: { contents?: Contents }): Promise<string>;
declare function export_archive(model: ModelSource, path?: undefined, options?: { contents?: Contents }): Promise<Uint8Array>;
/** Write a model with its recipe in a `.n4a` file, and give the path. Without `path`, the bytes of the file. */
export { export_archive as export };
/** Read a model from its `.n4a` or `.onnx` file. */
export function load_model(path: string | Uint8Array): Promise<Model>;
/** A session with the model of a `.n4a` file. */
export function load_session(path: string | Uint8Array): Promise<Session>;
export function inspect_n4a(path: string | Uint8Array): Promise<Answer>;
export function trained_on(object: ModelSource, data: Data): Promise<boolean>;
export function training_columns(object: ModelSource | Data, data: Data): Promise<number[][]>;
/** Core's exact text of an answer, as a calibration or an explanation. */
export function native_json(object: Answer): string;

export interface CalibrationOptions {
  coverages?: number | readonly number[]; unit?: string; group_by?: string | readonly string[]; multi_target_policy?: string; small_sample_policy?: string;
  training_unit_ids?: Names; training_ids?: Names;
}
export interface PredictionRows { sample_ids: string[]; numbered_rows: boolean; metadata: Metadata; groups: (number | string | null)[] | null }
/** The values of a model: one list, a matrix, or one list for each target. */
export type Estimates = Numbers | Matrix | Record<string, Numbers>;
type ModelOutput = Estimates | (Omit<Points, 'sample_ids'> & { sample_ids?: Names });
type Predictor = (x: number[][], rows: PredictionRows) => ModelOutput | Promise<ModelOutput>;
type AuditModel = ModelSource | Predictor | { predict: Predictor };
export interface RowNames { unit_ids?: Names; groups?: Metadata; origin_ids?: Names }
export function calibrate(model: AuditModel, data: Data, options?: CalibrateOptions & { archive?: string }): Promise<Answer>;
/** With `archive: true`, the bytes of a copy of the `.n4a` file of the model with its calibration. */
export function calibrate(model: string | Uint8Array, data: Data, options: CalibrationOptions & { selector?: Selector; archive: true }): Promise<Uint8Array>;
/** What a calibration says of its rows, to tell rows without names from others. Give it back as it is. */
export interface RowIdentity { dataset: unknown; numbered_rows: string[] }
type CalibratedRows = CalibrationOptions & RowNames & { classes?: readonly (string | number)[]; augmented?: readonly boolean[]; row_identity?: RowIdentity };
/** The same from `Predictions`, or from arrays with their `sample_ids`. `y_true` is null for the measured values of the predictions. */
export function calibrate_predictions(y_true: Targets | null, y_pred: Predictions | Estimates, sample_ids?: Names | null,
  options?: CalibratedRows & { model?: string | Uint8Array; archive?: string }): Promise<Answer>;
export function calibrate_predictions(y_true: Targets | null, y_pred: Predictions | Estimates, sample_ids: Names | null | undefined,
  options: CalibratedRows & { model: string | Uint8Array; archive: true }): Promise<Uint8Array>;
/** A calibration: the answer of `calibrate`, or a `.n4a` file that has one. */
export type Calibration = Answer | string | Uint8Array;
/** Apply a calibration to `Predictions`, or to arrays with their `sample_ids`. With `y_true`, its coverage. */
export function apply_calibration(calibration: Calibration, y_pred: Predictions | Estimates, sample_ids?: Names | null,
  options?: RowNames & { y_true?: Targets; row_identity?: RowIdentity; given_ids?: Names }): Promise<Answer>;
/** The same predictions with their `intervals` or their `class_sets`. */
export function predict_calibrated(calibration: Calibration, prediction: Predictions): Promise<Predictions>;
/** The coverage and the width of the intervals of `predict_calibrated`, on the measured values of the predictions unless others are
 * given. */
export function conformal_metrics(prediction: Predictions, measured?: Targets): Promise<Answer[]>;
export interface AuditOptions {
  mode?: string; selector?: Selector; slice_by?: string | readonly string[]; training_ids?: Names; calibration?: Answer | { data: Data; selector?: Selector } & CalibrationOptions;
}
export function robustness(model: AuditModel, data: Data, scenarios?: string | Answer | readonly Answer[],
  options?: RobustnessOptions): Promise<Answer>;
export interface Points { sample_ids: Names; values: Estimates; classes?: readonly (string | number | boolean)[]; labels?: readonly (string | number | boolean)[] }
export interface Case { points: Points; calibration?: Points; scenario?: Answer }
export function robustness_report(data: Data, reference: Case, scenarios: readonly Case[], options?: AuditOptions): Promise<Answer>;
export function robustness_rows(report: Answer): Promise<Answer[]>;
export function change_spectra(datasets: Data | readonly Data[], scenario: Answer, options?: { sources?: string | readonly string[] }): Promise<Dataset[]>;

/** A folder that keeps runs, recipes, records and predictions, at the revision that it had when it was opened.
 *
 *     const space = await open_workspace('wheat');
 *     console.log(await (await space.results({ dataset: 'corn' })).models.sort('test.rmse').table());
 *
 * A write of this object moves it to its own revision. Every read is refused once another program wrote: open the workspace again. */
export class Workspace {
  private constructor();
  readonly path: string;
  readonly workspace_id: string;
  readonly revision: number;
  /** The runs with these values. */
  results(...options: Given<['run', 'dataset', 'status', 'project', 'started'], RunFilter>): Promise<Results>;
  /** Keep results, or the folder of `Results.save`. The answer has the ids of the runs. */
  add(results: Results | string, ...options: Given<['project'], { project?: string }>): Promise<string[]>;
  /** Remove runs, finished or failed. */
  remove_run(run: Several): Promise<void>;
  /** Remove the predictions and the files of models. Their scores stay. The answer counts the bytes, and `dry_run` only counts them. */
  remove_predictions(...options: Given<['run', 'models', 'dry_run'], { run: string; models: readonly string[]; dry_run?: boolean }>): Promise<Answer>;
  /** Put runs in a project. Null takes them out of their project. */
  set_project(run: Several, project: string | null): Promise<void>;
  /** The projects with their number of runs. */
  projects(): Promise<Table>;
  rename_project(project: string, name: string): Promise<void>;
  /** Keep the predictions of new samples. */
  save_predictions(predictions: Predictions, name: string, ...options: Given<['metadata'], { metadata?: Answer | null }>): Promise<void>;
  load_predictions(name: string): Promise<Predictions>;
  /** The names of the predictions that the workspace keeps. */
  saved_predictions(): Promise<Table>;
  /** Keep a recipe, and give its id. `from_run` is a run that gives its recipe when `recipe` is null. */
  save_recipe(name: string, recipe: Recipe | null, options?: { category?: string; description?: string; tags?: readonly string[]; replace?: boolean; from_run?: string }): Promise<string>;
  /** A recipe with its description. `pipeline` is what `run` takes. */
  recipe(recipe_id: string): Promise<Answer>;
  /** The recipes of a category, with one of `tags`, or with `text`. */
  find_recipes(...options: Given<['category', 'tags', 'text'], { category?: string; tags?: Several; text?: string }>): Promise<Table>;
  remove_recipe(recipe_id: string): Promise<void>;
  /** A record of a program, or null. */
  record(profile: string, record_id: string): Promise<any>;
  /** The records of a profile, the last one first. */
  records(...options: Given<['profile', 'offset', 'limit'], { profile: string; offset?: number; limit?: number }>): Promise<any[]>;
  /** Copy what another workspace has and this one does not. */
  merge(source: Workspace | string, ...options: Given<['dataset'], { dataset?: string }>): Promise<Answer>;
  /** Copy the workspace to a new folder, without the files that nothing uses. */
  backup(path: string): Promise<string>;
  /** Write the workspace in one file, which `import_workspace` reads. */
  export(path: string): Promise<string>;
  /** All the entries of the workspace. */
  index(): Promise<Answer>;
  /** Nothing stays open between two calls: this is here for the programs that close what they open. */
  close(): void;
}
export interface RunFilter {
  run?: Several; dataset?: Several; status?: Several; project?: Several;
  /** Limits of the day when the run started. */
  started?: { min?: string; max?: string };
}
export type WorkspacePlace = Workspace | string;
export function get_active_workspace(): Promise<string>;
export function set_active_workspace(path?: string): Promise<string>;
export function workspace(path: WorkspacePlace, operation: string, fields?: Record<string, unknown>): Promise<any>;
export function create_workspace(path: string, name?: string): Promise<Workspace>;
export function open_workspace(path: string): Promise<Workspace>;
export function import_workspace(archive: string, path: string): Promise<Workspace>;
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
/** A chart of an explanation or of a dataset. Results, models and predictions have their own method `chart`. `explanation` is also the
 * answer of `compare_preprocessings`, and `results` are those of a run on the dataset, for `exclusion_chart`. The answer is the path of `file`, the text of the picture with `format`, or the description. */
export function chart(name: string | Answer, options?: { explanation?: unknown; dataset?: Data; results?: Results; pipeline?: Recipe; random_state?: number | bigint;
  file?: string; format?: 'svg' | 'html'; renderer?: string | Step; [option: string]: unknown }): Promise<any>;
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
export const upstreams: readonly Upstream[];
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
export { N4aContainer, open_n4a_container, write_n4a_container, write_n4a_stream } from './n4a.js';
export { inspect_n4a_container, N4aInspectionSession } from './n4a-inspection.js';
export { write_onnx_linear, inspect_onnx_linear, predict_onnx_linear } from './onnx-linear.js';
export type { OnnxLinearAxes, OnnxLinearInput, OnnxLinearInspection, OnnxLinearOrt, OnnxLinearPrediction } from './onnx-linear.js';
export { write_onnx_neural, inspect_onnx_neural, predict_onnx_neural } from './onnx-neural.js';
export type { OnnxNeuralAxes, OnnxNeuralInput, OnnxNeuralInspection, OnnxNeuralOrt, OnnxNeuralPrediction } from './onnx-neural.js';
export type { N4aInspectionDocument, N4aInspectionPort, N4aInspectionArtifact, N4aOwnerPreview } from './n4a-inspection.js';
export type { N4aBytes, N4aChunkStream, N4aContainerView, N4aMemberBytes, N4aMemoryOptions, N4aOpenOptions, N4aRandomAccessSource, N4aSink, N4aSource, N4aWriteOptions, N4aWriteReceipt, N4aWriteResult } from './n4a.js';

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
export function remove_tag(data: Dataset, name: string): Promise<Dataset>;
export function set_folds(data: Dataset, folds: Fold[]): Promise<Dataset>;
export function declare(data: Dataset, settings: Record<string, unknown>): Promise<Dataset>;
export function add_metadata(data: Dataset, metadata: Metadata): Promise<Dataset>;
export function add_metadata_column(data: Dataset, column: string, values: Metadata[string]): Promise<Dataset>;
export function update_metadata(data: Dataset, column: string, values: Metadata[string], selector?: Selector, include_augmented?: boolean): Promise<Dataset>;
export function add_targets(data: Dataset, values: Targets): Promise<Dataset>;
export function add_samples(data: Dataset, X: Matrix | Record<string, Matrix>, indexes?: { partition?: string | readonly string[]; sample?: Names }, bands?: Pick<DatasetOptions, 'wavelengths' | 'unit' | 'feature_names'>): Promise<Dataset>;
export function augment_samples(data: Dataset, X: Matrix | Record<string, Matrix>, augmentation: string, selector?: Selector, count?: number | Numbers): Promise<Dataset>;
export function signal_type(data: Dataset, src?: number, redetect?: boolean): Promise<string>;

export function generate(choices: Record<string, unknown[]>, options?: {
  strategy?: 'cartesian' | 'random' | 'zip'; constraints?: Answer; count?: number; random_state?: number; max_variants?: number;
}): Promise<Answer[]>;
