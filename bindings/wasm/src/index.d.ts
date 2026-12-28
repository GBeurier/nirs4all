// The functions of every language, then the parts that the products read.
import type { Controller, ControllerFunctions } from './host.js';

export type Numbers = readonly number[] | Float32Array | Float64Array;
/** The rows of a matrix. `NaN` and `null` are missing values. */
export type Matrix = readonly (Numbers | readonly (number | null | bigint)[])[] | { data: Numbers; rows: number; cols: number };
export type Targets = Numbers | readonly (string | boolean | number | null)[] | Matrix | Record<string, readonly (string | number | null)[]>;
export type Names = readonly (string | number | bigint)[];
export type Metadata = Record<string, readonly (string | number | boolean | null | undefined)[]>;
/** An answer of Core, with the names of docs/. `nativeJSON` gives its exact text. */
export type Answer = Record<string, any>;

export interface Fold { fold_id: string; train_sample_ids: readonly string[]; validation_sample_ids: readonly string[] }
export interface DatasetOptions {
  sampleIds?: Names; metadata?: Metadata; groups?: string | readonly (string | number | null)[]; repetition?: string;
  /** The metadata column of a unit larger than the sample: its rows count once in the scores. */
  independentUnitIds?: string;
  /** One name for all rows, one for each, or the numbers of the rows of each partition, from 0. */
  partition?: string | readonly string[] | Record<string, Numbers>;
  /** The column of the target, when `X` is the path of one table. */
  target?: string; wavelengths?: Numbers; unit?: string; featureNames?: Names; targetNames?: readonly string[];
  taskType?: 'regression' | 'classification'; folds?: readonly Fold[]; aggregate?: unknown; operands?: unknown; name?: string;
}
export interface Dataset { readonly record: string; toJSON(): Answer }
/** Files that IO reads (not on a page): a table, a file of an instrument, a folder, several files, or a configuration. */
export type Files = string | readonly string[] | Record<string, unknown>;
/** A dataset, its record, its files, a matrix, or the arguments of `dataset` in one object. */
export type Data = Dataset | string | Matrix | { X: Matrix | Record<string, Matrix> | Files; y?: Targets } & DatasetOptions | Answer;
export function dataset(X: Data | Record<string, Matrix> | Files, y?: Targets | null, options?: DatasetOptions): Promise<Dataset>;

/** A recipe: its steps, an object that holds them, JSON text, or the path of a JSON or YAML file. */
export type Recipe = string | readonly unknown[] | Record<string, unknown>;
export interface Step { class: string; params: Record<string, unknown> }
export function operator(name: string, params?: Record<string, unknown>): Step;
export function controller(functions: ControllerFunctions): Controller;
export interface ExpandOptions { seed?: number; sample?: number; start?: number; stop?: number; changes?: boolean }
export function expandRecipe(recipe: Recipe, options?: ExpandOptions): Promise<Answer>;
export function generateVariants(recipe: unknown, options?: ExpandOptions): Promise<unknown[]>;
export function getKeywordRegistry(): Promise<Answer[]>;
/** `unknown` has no number. */
export interface StepColumns { form: 'exact' | 'at_most' | 'unknown'; columns?: number }
export interface PipelineColumns extends Answer {
  steps: { step: number; kind: string; operators: string[]; reads: StepColumns; gives: StepColumns; branch?: string;
    sources?: string[]; variants?: number[]; refusal?: string }[];
  variants: Answer[][] | null; refusal: string | null;
}
export function pipelineColumns(recipe: Recipe, data: Data | number | Record<string, number>, options?: { sourceId?: string }): Promise<PipelineColumns>;

export interface Tuning {
  /** Receives the finished trials after each new one. `false` stops the search. */
  progressCallback?: (found: { checkpoint: Answer }) => boolean | void;
  [option: string]: unknown;
}
export interface RunOptions {
  name?: string; randomState?: number | bigint; refit?: unknown; selection?: unknown; tuning?: Tuning; nJobs?: number;
  checkpoint?: string; saveArtifacts?: boolean; workspacePath?: string; saveCharts?: boolean; resultsPath?: string; testData?: Data;
  sourceId?: string; predictionNames?: readonly string[];
  /** Receives each finished task. An error that it throws stops the run. */
  progress?: (task: Answer) => void;
}
export interface Model {
  readonly kind: 'run' | 'runs' | 'fit' | 'multimodal'; readonly runId: string | string[] | undefined; readonly charts: string[];
  readonly config: Answer | undefined; readonly outcome: Answer; readonly run: Answer | undefined; readonly blocks: Answer[] | Answer[][] | undefined;
  readonly failed: Answer[] | undefined; toJSON(): Answer;
}
export interface Session {
  model: Model | undefined; readonly pipeline: Recipe | undefined; readonly options: RunOptions | undefined;
  run(data: Data | readonly Data[], options?: RunOptions): Promise<Model>;
}
/** A result, a session, or the path or the bytes of a `.n4a` file. */
export type ModelSource = Model | Session | string | Uint8Array;
export function run(pipeline: Recipe | readonly Recipe[], data: Data | readonly Data[], options?: RunOptions): Promise<Model>;
export function runMultimodal(data: Data, pipeline: Recipe, sourcePolicies: unknown): Promise<Model>;
export function session(pipeline?: Recipe, options?: RunOptions): Session;
/** Which rows were predicted, when their names alone do not say it. Give it back as it is. */
export interface RowIdentity { dataset: unknown; numbered_rows: string[] }
export interface Prediction extends Answer {
  y_pred: any[]; raw_values: number[] | number[][]; sample_ids: string[]; target_names: string[]; y_proba?: number[][] | number[][][]; class_names?: (string | number)[] | (string | number)[][]; cut_points?: number[][];
  row_identity?: RowIdentity; unnamed_matrix?: boolean;
}
export function predict(model: ModelSource, data: Data, options?: { sampleIds?: Names }): Promise<Prediction>;
export interface RowTable extends Answer { sample_ids: string[]; values: number[][] }
export function transform(model: ModelSource, data: Data, step?: string, options?: { sampleIds?: Names }): Promise<RowTable[]>;
export function retrain(model: ModelSource, data: Data, options?: { mode?: 'full' | 'transfer'; newModel?: Recipe; randomState?: number | bigint }): Promise<Model>;
export type ResultKind = 'top' | 'best' | 'query' | 'report' | 'models' | 'classes' | 'notes' | 'validate' | 'compare' | 'summary' | 'steps';
export function results(from: Model | Session | Workspace | Experiment, what?: ResultKind, options?: Record<string, unknown>): Promise<any>;
export function model(from: Model | Session | Workspace, row?: string | Answer): Promise<Model>;
export function explain(model: ModelSource, data: Data, options?: Record<string, unknown>): Promise<Answer>;
declare function exportModel(model: ModelSource): Promise<Uint8Array>;
declare function exportModel(model: ModelSource, path: string): Promise<string>;
export { exportModel as export };
export function loadModel(file: string | Uint8Array): Promise<Model>;
export function loadSession(file: string | Uint8Array): Promise<Session>;
export function inspectN4a(file: string | Uint8Array): Promise<Answer>;
export function trainedOn(model: ModelSource, data: Data): Promise<boolean>;
export function trainingColumns(trained: ModelSource | Data, data: Data): Promise<number[][]>;
export interface ScoringTargets { values: any[]; validity_mask: any[]; task_type: 'binary_classification' | 'multiclass_classification' }
export function scoringTargets(prediction: Prediction, values: ArrayLike<any>, validityMask?: ArrayLike<any>): Promise<ScoringTargets | null>;
export function nativeJSON(value: Model | Answer): string;

export interface CalibrationOptions {
  coverages?: number | readonly number[]; unit?: string; groupBy?: string | readonly string[]; multiTargetPolicy?: string; smallSamplePolicy?: string;
  trainingUnitIds?: Names; trainingIds?: Names;
}
export interface PredictionRows { sampleIds: string[]; numberedRows: boolean; metadata: Metadata; groups: (number | string | null)[] | null }
type ModelOutput = Numbers | Matrix | Omit<Points, 'sample_ids'>;
type Predictor = (x: number[][], rows: PredictionRows) => ModelOutput | Promise<ModelOutput>;
type AuditModel = ModelSource | Predictor | { predict: Predictor };
export interface RowNames { unitIds?: Names; groups?: Metadata; originIds?: Names }
export function calibrate(model: AuditModel, data: Data, options?: CalibrationOptions & { partition?: string; archive?: string }): Promise<Answer>;
/** With `archive: true`, the bytes of a copy of the `.n4a` file of the model with its calibration. */
export function calibrate(model: string | Uint8Array, data: Data, options: CalibrationOptions & { partition?: string; archive: true }): Promise<Uint8Array>;
export function calibratePredictions(yTrue: Targets, yPred: Numbers | Matrix, sampleIds: Names, options?: CalibrationOptions & RowNames & {
  classes?: readonly (string | number)[]; augmented?: readonly boolean[]; model?: string | Uint8Array; archive?: string }): Promise<Answer>;
export function calibratePredictions(yTrue: Targets, yPred: Numbers | Matrix, sampleIds: Names, options: CalibrationOptions & RowNames & {
  classes?: readonly (string | number)[]; augmented?: readonly boolean[]; model: string | Uint8Array; archive: true }): Promise<Uint8Array>;
export function applyCalibration(calibration: Answer | string, yPred: Numbers | Matrix, sampleIds: Names, options?: RowNames & { yTrue?: Targets; rowIdentity?: RowIdentity; givenIds?: Names }): Promise<Answer>;
export interface Interval { coverage: number; target: number; lower: number[]; upper: number[] }
export interface CalibratedPrediction extends Prediction { intervals: Interval[]; calibration: Answer | string }
export function predictCalibrated(calibration: Answer | string, prediction: Prediction | Numbers | readonly Numbers[],
  options?: { sampleIds?: Names; unitIds?: Names; groups?: Metadata }): Promise<CalibratedPrediction>;
export function conformalMetrics(prediction: CalibratedPrediction, yTrue: Targets, options?: { sampleIds?: Names; unitIds?: Names; groups?: Metadata }): Promise<Answer[]>;
export interface AuditOptions {
  mode?: string; partition?: string; sliceBy?: string | readonly string[]; trainingIds?: Names; calibration?: Answer | { data: Data; partition?: string } & CalibrationOptions;
}
export function robustness(model: AuditModel, data: Data, scenarios: string | Answer | readonly Answer[],
  options?: AuditOptions & { training?: Data; sources?: string | readonly string[]; operands?: unknown }): Promise<Answer>;
export interface Points { sample_ids: Names; values: Numbers | Matrix; classes?: readonly (string | number | boolean)[]; labels?: readonly (string | number | boolean)[] }
export interface Case { points: Points; calibration?: Points; scenario?: Answer }
export function robustnessReport(data: Data, reference: Case, scenarios: readonly Case[], options?: AuditOptions): Promise<Answer>;
export function robustnessRows(report: Answer): Promise<Answer[]>;
export function changeSpectra(datasets: Data | readonly Data[], scenario: Answer, options?: { sources?: string | readonly string[] }): Promise<string[]>;

export interface Workspace { readonly kind: 'workspace'; readonly path: string; readonly workspaceId: string; readonly revision: number }
export interface Experiment extends Answer { readonly kind: 'experiment'; readonly path?: string; readonly model?: string | Uint8Array }
export type WorkspacePlace = Workspace | string;
export function getActiveWorkspace(): Promise<string>;
export function setActiveWorkspace(path?: string): Promise<string>;
export function workspace(workspace: WorkspacePlace, operation: string, fields?: Record<string, unknown>): Promise<any>;
export function createWorkspace(path: string, projectId?: string): Promise<Workspace>;
export function openWorkspace(path: string): Promise<Workspace>;
export function importWorkspace(archive: string, path: string): Promise<Workspace>;
export function saveExperiment(run: ModelSource, destination: string, modelArchive?: string): Promise<Experiment>;
export function openExperiment(from: string | Record<string, Uint8Array>): Promise<Experiment>;
export interface RecordOptions { name?: string; id?: string; metadata?: Record<string, unknown> }
export function saveWorkspaceCalibratedResult(workspace: WorkspacePlace, calibration: Answer, options?: RecordOptions): Promise<string>;
export function loadWorkspaceCalibratedResult(workspace: WorkspacePlace, id: string): Promise<Answer>;
export function saveWorkspaceRobustnessReport(workspace: WorkspacePlace, report: Answer, options?: RecordOptions): Promise<string>;
export function loadWorkspaceRobustnessReport(workspace: WorkspacePlace, id: string): Promise<Answer>;

export function command(name: string, options?: Record<string, unknown>, record?: unknown): Promise<any>;
export function chart(name: string | Answer, options?: { result?: unknown; dataset?: Data; renderer?: string | Step; [option: string]: unknown }): Promise<any>;
export function resolvePythonRuntime(requirements: unknown, python: string, uv: string, wheelhouse: string): Promise<Answer>;
export function resolveRRuntime(requirements: unknown, bundle: string): Promise<Answer>;
export function preparePythonRuntime(lock: unknown, destination: string, python: string, uv: string, wheelhouse: string, restoreInventorySha256?: string): Promise<Answer>;
export function prepareRRuntime(lock: unknown, destination: string, bundle: string, restoreInventorySha256?: string): Promise<Answer>;
export function bindTrainingRuntimes(trainingRequest: string, request: unknown): Promise<Answer>;
export function restoreRuntimes(workspace: string, request: unknown, destination: string): Promise<Answer>;
/** Use Core and Methods compiled to WebAssembly also in Node.js, as a page does. */
export function useWasm(settings?: false | { methods?: unknown; onTrainingAugmentation?: (receipt: Answer) => void }): void;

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
    | 'native-n4a-canonical' | 'n4a-container' | 'onnx-linear-regression';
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
  runtimeSurfaces: readonly RuntimeSurface[];
  executionProfiles: ExecutionProfiles;
}

export interface ArchiveV2ReplayDataset {
  X: Float64Array | readonly number[] | readonly (readonly number[])[];
  rows?: number;
  cols?: number;
  n_samples?: number;
  n_features?: number;
  sampleIds?: readonly string[];
  sample_ids?: readonly string[];
}

export interface JsEstimatorDataset {
  sampleIds: string[];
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
  derive_controller_manifest_json(specJson: string): string;
  validate_controller_manifest_json(manifestJson: string): void;
}

export interface JsEstimatorControllerOptions {
  dagMl: DagMlModelControllerModule;
  controllerId: string;
  controllerVersion?: string;
  createEstimator(context: { params: Record<string, unknown>; seed: number; exactSeed: string | null }): JsEstimator;
  restoreEstimator?: (model: unknown) => JsEstimator;
  dataset: JsEstimatorDataset & { y: Float64Array | number[] };
  /** The final model learns the rows that a fold names. A warning counts the other rows. */
  foldSet: {
    sample_ids: string[];
    folds: { fold_id: string; train_sample_ids: string[]; validation_sample_ids: string[] }[];
  };
  targetName?: string;
  operatorSelectors?: Record<string, unknown>[];
  paramsForTask?: (params: Record<string, unknown>) => Record<string, unknown>;
}

export interface AsyncJsEstimatorControllerOptions extends Omit<JsEstimatorControllerOptions, 'createEstimator' | 'restoreEstimator'> {
  createEstimator(context: { params: Record<string, unknown>; seed: number; exactSeed: string | null }): JsEstimator | Promise<JsEstimator>;
  restoreEstimator?: (model: unknown) => JsEstimator | Promise<JsEstimator>;
}

export interface AsyncJsEstimatorController {
  manifest: Record<string, unknown>;
  invokeAsync(controllerId: string, taskJson: string, exactSeed: string | null): Promise<string>;
  setPredictionDataset(dataset: JsEstimatorDataset): void;
  fitFull(params?: Record<string, unknown>, seed?: string): Promise<JsEstimator>;
  predict(dataset: JsEstimatorDataset): Promise<number[]>;
  exportModel(): Promise<unknown>;
  importModel(payload: unknown): Promise<void>;
}

export interface JsEstimatorController {
  manifest: Record<string, unknown>;
  invoke(controllerId: string, taskJson: string, exactSeed: string | null): string;
  setPredictionDataset(dataset: JsEstimatorDataset): void;
  fitFull(params?: Record<string, unknown>, seed?: string): JsEstimator;
  predict(dataset: JsEstimatorDataset): number[];
  exportModel(): {
    schema: 'nirs4all.js-estimator-model.v1';
    controllerId: string;
    controllerVersion: string;
    nFeatures: number;
    model: unknown;
  };
  exportModelAsync(): Promise<{
    schema: 'nirs4all.js-estimator-model.v1';
    controllerId: string;
    controllerVersion: string;
    nFeatures: number;
    model: unknown;
  }>;
  importModel(payload: unknown): void;
  importModelAsync(payload: unknown): Promise<void>;
}

export function createDagMlNodeResult(
  task: Record<string, unknown>,
  prediction?: { sampleIds: string[]; values: number[][]; targetNames: string[] } | null,
): Record<string, unknown>;
export function createDagMlModelManifest(options: {
  dagMl: DagMlModelControllerModule;
  controllerId: string;
  controllerVersion?: string;
  operatorSelectors?: Record<string, unknown>[];
  priority?: number;
  artifactPolicy?: 'host_only' | 'serializable' | 'content_addressed' | 'replay_required';
}): Record<string, unknown>;

export function createJsEstimatorController(options: JsEstimatorControllerOptions): JsEstimatorController;
/** Host async phase adapter; not accepted by DAG-ML's synchronous WASM callback. */
export function createAsyncJsEstimatorController(options: AsyncJsEstimatorControllerOptions): AsyncJsEstimatorController;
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
  archiveId: string;
  archiveSha256: string;
  artifactId: string;
  bindingId: string;
  nodeId: string;
  portName: string;
  nativePredictorDescriptor: NativePredictorDescriptorV1;
  sampleIds: readonly string[];
  targetNames: readonly string[];
  data: readonly number[];
  rows: number;
  cols: number;
}

export const upstreams: readonly Upstream[];
export function capabilityManifest(): CapabilityManifest;
export function loadMethodsWasm(): Promise<unknown>;
export function methodsWasm(): unknown;
export function loadDagMlWasm(): Promise<unknown>;
export function loadDagMlDataWasm(): Promise<unknown>;
export function loadDatasetsWasm(): Promise<unknown>;
export function loadDataIoWasm(): Promise<{ formats: unknown; io: unknown }>;

export function loadPipelineDefinition(
  source: string | unknown[] | Record<string, unknown>,
  options?: { methods?: unknown },
): Promise<PipelineDefinition>;
/** Class names occurring in the supplied definition, not a supported-operator list. */
export function portableClassNames(definition: PipelineDefinition | unknown[] | Record<string, unknown>): Promise<string[]>;
export function loadArchiveV2Native(): Promise<{
  n4m_host_controller_specs_json(manifest: string): string;
  n4m_terminal_procedure_refs_json(manifest: string): string;
  n4m_terminal_procedure_role_refs_json(manifest: string): string;
  lower_staged_selection_recipe_json(recipe: string): string;
}>;
/** Host-authorized call options; the optional memory budget is the only bound on a call. */
export interface NativePackageReadOptions {
  entrypoint?: string;
  memoryBudgetBytes?: number | bigint;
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
 * `trainingOutcome` is null for a standalone Package V3.
 */
export interface PortableArchiveV2Payloads {
  archiveId: string;
  archiveSha256: string;
  manifest: Record<string, unknown>;
  members: Readonly<Record<string, Uint8Array>>;
  package: Uint8Array;
  trainingOutcome: Uint8Array | null;
  view: Readonly<NativePackageView>;
}
export function readPortableArchiveV2(
  archiveBytes: ArrayBuffer | ArrayBufferView,
  options?: NativePackageReadOptions,
): Promise<PortableArchiveV2Payloads>;
/** Calibration by immutable-base carry through Core (`calibrate-external`); never a fresh writer. */
export function inspectMethodsArchiveV2Predictors(
  archiveBytes: ArrayBuffer | ArrayBufferView,
  options?: NativePackageReadOptions,
): Promise<readonly NativePredictorDescriptorV1[]>;
export function replayMethodsArchiveV2(
  archiveBytes: ArrayBuffer | ArrayBufferView,
  dataset: ArchiveV2ReplayDataset,
  options?: { methods?: unknown } & NativePackageReadOptions,
): Promise<ArchiveV2ReplayResult>;

/** Prefix of the language-neutral n4m role step token `n4m:<catalog method id>`. */
export { N4aContainer, inspectN4aBytes, openN4aContainer, predictN4aNative, produceN4aNative, retrainN4aNative, writeN4aContainer, writeN4aStream } from './n4a.js';
export { inspectN4aContainer, N4aInspectionSession } from './n4a-inspection.js';
export { writeOnnxLinear, inspectOnnxLinear, predictOnnxLinear } from './onnx-linear.js';
export type { OnnxLinearAxes, OnnxLinearInput, OnnxLinearInspection, OnnxLinearOrt, OnnxLinearPrediction } from './onnx-linear.js';
export type { N4aInspectionDocument, N4aInspectionPort, N4aInspectionArtifact, N4aOwnerPreview } from './n4a-inspection.js';
export type { N4aBytes, N4aChunkStream, N4aContainerView, N4aMemberBytes, N4aMemoryOptions, N4aOpenOptions, N4aPrediction, N4aProduction, N4aRuntimeOptions, N4aRandomAccessSource, N4aSink, N4aSource, N4aTrainOptions, N4aView, N4aWriteOptions, N4aWriteReceipt, N4aWriteResult, PredictN4aOptions, ProduceN4aOptions } from './n4a.js';

/** Partition, sample ids, tags and metadata conditions. */
export type Selector = Record<string, unknown>;
export interface DatasetRows {
  position: number[]; sample: Names; partition: string[]; origin: Names; augmentation: (string | null)[];
}
export function rows(data: Dataset, selector?: Selector, includeAugmented?: boolean): Promise<DatasetRows>;
export function datasetSummary(data: Dataset): Promise<Answer>;
export function bands(data: Dataset, unit?: 'nm' | 'cm-1', src?: number): Promise<number[]>;
export function x(data: Dataset, selector?: Selector, includeAugmented?: boolean): Promise<(number | null)[][]>;
export function xRows(data: Dataset, sample: Names): Promise<(number | null)[][]>;
export function y(data: Dataset, selector?: Selector, includeAugmented?: boolean): Promise<(number | string | null)[][]>;
export function metadata(data: Dataset, selector?: Selector, includeAugmented?: boolean): Promise<Metadata>;
export function metadataNumeric(data: Dataset, column: string, selector?: Selector, method?: 'label' | 'onehot', includeAugmented?: boolean): Promise<Answer>;
export function getTag(data: Dataset, name: string, selector?: Selector): Promise<unknown[]>;
export function setTag(data: Dataset, name: string, sample: Names, values: unknown): Promise<Dataset>;
export function setFolds(data: Dataset, folds: Fold[]): Promise<Dataset>;
export function declare(data: Dataset, settings: Record<string, unknown>): Promise<Dataset>;
export function addMetadata(data: Dataset, table: Metadata): Promise<Dataset>;
export function addMetadataColumn(data: Dataset, column: string, values: Metadata[string]): Promise<Dataset>;
export function updateMetadata(data: Dataset, column: string, values: Metadata[string], selector?: Selector, includeAugmented?: boolean): Promise<Dataset>;
export function addTargets(data: Dataset, values: Targets): Promise<Dataset>;
export function addSamples(data: Dataset, X: Matrix | Record<string, Matrix>, options?: Pick<DatasetOptions, 'partition' | 'sampleIds' | 'wavelengths' | 'unit' | 'featureNames'>): Promise<Dataset>;
export function augmentSamples(data: Dataset, X: Matrix | Record<string, Matrix>, augmentation: string, selector?: Selector, count?: number | Numbers, bands?: Pick<DatasetOptions, 'wavelengths' | 'unit' | 'featureNames'>): Promise<Dataset>;
export function signalType(data: Dataset, src?: number, redetect?: boolean): Promise<string>;

/** Descriptive scores for truth and predicted arrays, or pooled and mean scores for folds. */
export function diagnostics(request: {
  task: 'regression' | 'classification' | 'binary_classification' | 'multiclass_classification';
  truth?: Targets; predicted?: Targets; metric?: string; folds?: readonly Answer[];
  predictionKind?: 'labels' | 'probabilities' | 'binary_scores'; classLabels?: Names;
  multiclass?: boolean; decisionsOnly?: boolean;
}): Promise<Record<string, number | null>>;
