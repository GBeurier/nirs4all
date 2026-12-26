export { runBrowserNumericalProcedure, runBrowserPipeline, loadBrowserPipeline, predictBrowserPipeline, BrowserNativePipeline } from './browser-native-pipeline.js';
export type { BrowserStackRecipe, BrowserRuntimeOptions, BrowserOperands, BrowserOperation, ProcedureMatrix } from "./browser-native-pipeline.js";
/** Run staged Methods estimators and nested stacks with the Core controller. */
export function runStagedSelectionPipeline(
  dataset: import("./browser-native-pipeline.js").BrowserNativeDatasetRecord,
  options: import("./browser-native-pipeline.js").BrowserRuntimeOptions & {stack: import("./browser-native-pipeline.js").BrowserStackRecipe}
): Promise<import("./browser-native-pipeline.js").BrowserNativePipeline>;
export function runStagedSelectionPipeline(
  dataset: import("./browser-native-pipeline.js").BrowserNativeDatasetRecord,
  options: import("./browser-native-pipeline.js").BrowserNativePipelineOptions
): ReturnType<typeof import("./browser-native-pipeline.js").runBrowserPipeline>;
/** Run a DAG-ranked selection recipe with a registered host task controller. */
export function runStagedSelectionPipeline(
  recipe: string,
  invoke: (taskJson: string) => string,
  options?: { dagMl?: { execute_staged_selection_json(recipe: string, invoke: (taskJson: string) => string): string } }
): Promise<string>;

export { openExperiment } from './result-view.js';
export type {
  ExperimentResult, NativeLinkedScoreSummary, NativePredictionRow, NativeResultReport,
  NativeResultsManifest, OofAverageBlock,
} from './result-view.js';
export { Workflow, run, predict, retrain, exportWorkflow, load } from './workflow.js';
export type { WorkflowOptions, WorkflowExport, WorkflowPrediction, DagWorkflowReplayResult } from './workflow.js';

export interface Upstream {
  key: 'dag_ml' | 'dag_ml_data' | 'formats' | 'io' | 'datasets' | 'methods';
  candidates: readonly string[];
  role: string;
}

export interface UpstreamProxy {
  key: Upstream['key'];
  import(): Promise<unknown>;
}

export interface LocalImplementationRegistry {
  register_loss(lossReference: unknown, implementation: unknown): unknown;
  register_metric(metricReference: unknown, implementation: unknown): unknown;
  bind_training_loss(nodeTask: unknown, roleIndex?: number): unknown;
}

export interface LocalImplementationRegistryModule<T extends LocalImplementationRegistry = LocalImplementationRegistry> {
  LocalImplementationRegistry: new () => T;
}

export interface PipelineDefinition {
  name: string;
  description: string;
  random_state?: number;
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
export function createN4mModelController(
  options: Omit<JsEstimatorControllerOptions, 'controllerId' | 'createEstimator' | 'restoreEstimator'> & {
    controllerId?: string;
    modelType: string;
    methods: {
      fitModel(modelType: string, X: { data: Float64Array; rows: number; cols: number },
        y: { data: Float64Array; rows: number; cols: number }, nComponents: number,
        params: number[]): unknown;
      predictModel(model: unknown, X: { data: Float64Array; rows: number; cols: number }):
        { data: Float64Array; rows: number; cols: number };
    };
  },
): JsEstimatorController;
export function createRandomForestController(
  options: Omit<JsEstimatorControllerOptions, 'controllerId' | 'createEstimator' | 'restoreEstimator'> & {
    controllerId?: string;
    task?: 'regression' | 'classification';
  },
): Promise<JsEstimatorController>;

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
export const runtimeSurfaces: readonly RuntimeSurface[];
export function capabilityManifest(): CapabilityManifest;
export function executionProfiles(): ExecutionProfiles;

export function upstream(name: string): Upstream | null;
export function importUpstream(name: string): Promise<unknown>;
export function loadFormats(): Promise<unknown>;
export function loadIo(): Promise<unknown>;
/** IO-owned assembled schema 3 decoder; requires the optional IO 0.4 peer. */
export function loadIoAssembledWire(): Promise<{ decodeAssembledFull(value: unknown): unknown }>;
export function loadDatasets(): Promise<unknown>;
export function loadMethods(): Promise<unknown>;
export function loadDagMl(): Promise<unknown>;
export function loadDagMlData(): Promise<unknown>;
export function localImplementationRegistry<T extends LocalImplementationRegistry = LocalImplementationRegistry>(
  dagMlModule?: LocalImplementationRegistryModule<T> | null,
): Promise<T>;
export function loadPortableStack(keys?: readonly string[]): Promise<Record<string, unknown>>;
export function loadMethodsWasm(): Promise<unknown>;
export function methodsWasm(): unknown;
export function loadDagMlWasm(): Promise<unknown>;
export function loadDagMlDataWasm(): Promise<unknown>;
export function loadDatasetsWasm(): Promise<unknown>;
export function loadDataIoWasm(): Promise<{ formats: unknown; io: unknown }>;

export const formats: UpstreamProxy;
export const io: UpstreamProxy;
export const datasets: UpstreamProxy;
export const methods: UpstreamProxy;
export const dagMl: UpstreamProxy;
export const dagMlData: UpstreamProxy;

export interface BrowserPortableVariant {
  n_components: number;
  predictions: number[];
  /** Regression score. */
  rmse?: number;
  /** Classification score. */
  accuracy?: number;
  params: Record<string, unknown>;
  ordinal: string;
  variant_id: string;
}

export interface BrowserPortableEvaluation {
  profile: 'portable_linear_regression.v1' | 'portable_feature_regression.v1'
    | 'portable_linear_classification.v1' | 'portable_feature_classification.v1';
  owner_profile: 'pipeline_steps.v1';
  name: string;
  rows: number;
  cols: number;
  split: { kind: 'all' | 'KennardStone' | 'SPXY'; trainIndices: number[]; testIndices: number[] };
  splitter?: {
    type: 'KennardStone' | 'SPXY';
    params: { test_size: number };
    distance_prefix_length?: number;
  };
  identities: { sample_ids: string[]; training_sample_ids: string[]; evaluation_sample_ids: string[] };
  targets: number[];
  variants: BrowserPortableVariant[];
  selected: BrowserPortableVariant;
  /** Classification only: evaluated classes absent from the training rows. */
  unseen_validation_classes?: unknown;
  owner: { profile: string; decision: { selected_candidate_id: string; selected_score: number }; evidence: unknown };
}

/** Run the Core portable evaluator (regression or classification, linear or branched) with Methods WASM and return the full decision. */
export declare function runBrowserPortablePipeline(
  source: string | Record<string, unknown>,
  dataset: { X: number[][] | number[]; y: number[]; rows?: number; cols?: number }
    | import('./browser-native-pipeline.js').BrowserNativeDatasetRecord,
  options?: { sourceId?: string; methods?: unknown },
): Promise<BrowserPortableEvaluation>;

export function loadPipelineDefinition(
  source: string | unknown[] | Record<string, unknown>,
  options?: { methods?: unknown },
): PipelineDefinition;
/** Class names occurring in the supplied definition, not a supported-operator list. */
export function portableClassNames(definition: PipelineDefinition | unknown[] | Record<string, unknown>): string[];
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
export function calibrateNativePackage(
  baseBytes: ArrayBuffer | ArrayBufferView,
  outcomeBytes: ArrayBuffer | ArrayBufferView,
  packageBytes: ArrayBuffer | ArrayBufferView,
  containerId: string,
  options?: { entrypoint?: string; memoryBudgetBytes?: number | bigint },
): Promise<Uint8Array>;
/** New native Package V2 container bytes from exact TrainingOutcome and Package V2 JSON bytes. */
export function writeNativePredictorPackage(
  containerId: string,
  outcomeBytes: ArrayBuffer | ArrayBufferView,
  packageBytes: ArrayBuffer | ArrayBufferView,
  options?: { memoryBudgetBytes?: number | bigint },
): Promise<Uint8Array>;
/** New native Package V3 container bytes (storage and inspection only in WASM). */
export function writeNativeRefitPackage(
  containerId: string,
  packageBytes: ArrayBuffer | ArrayBufferView,
  options?: { memoryBudgetBytes?: number | bigint },
): Promise<Uint8Array>;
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
export const N4M_ROLE_PREFIX: 'n4m:';
/** Schema of the trained n4m role pipeline envelope shared with Python, R and Rust. */
export const N4M_TRAINED_PIPELINE_SCHEMA: 'nirs4all.n4m.trained_pipeline.v8';

/** A recipe step: `"n4m:<method id>"` or `{ class: "n4m:<method id>", params }`. */
export type N4mRoleStep = string | { class: string; params?: Record<string, unknown> };

export interface N4mRoleRecipe {
  pipeline: N4mRoleStep[];
}

export interface N4mRoleState {
  method_id: string;
  n4me_base64: string;
  sha256: string;
  /** The state embeds training rows (exported only with `allowTrainingRows`); absent in older envelopes. */
  contains_training_rows?: boolean;
  class_names?: (string | number)[];
}

export interface N4mTrainedPipelineEnvelope {
  schema: 'nirs4all.n4m.trained_pipeline.v8';
  recipe: N4mRoleRecipe;
  n_features: number;
  /** Fitted input column names, in order, when the fit had names. */
  feature_names?: string[];
  states: N4mRoleState[];
}

export interface N4mRoleDataset {
  X: Float64Array | number[] | readonly number[] | readonly (readonly number[])[];
  rows: number;
  cols: number;
  /** Column names: stored at fit, then renamed or reordered columns are refused. Without them, columns are positional. */
  featureNames?: string[];
}

export interface N4mRoleTrainingDataset extends N4mRoleDataset {
  /**
   * Responses of a final regressor (a vector, or one row of targets per sample) or labels of a
   * final classifier (integer ids, or names mapped in sorted order).
   */
  y?: Float64Array | readonly number[] | readonly (readonly number[])[] | readonly (string | number)[];
  sampleIds?: readonly string[];
  rowInputs?: N4mFitRowInputs;
  targetDomain?: N4mTargetDomain;
  orderedDraws?: N4mOrderedDraws;
  /** Named Methods fit inputs. Methods refuses inputs the recipe does not consume. */
  fitInputs?: {
    sampleWeight?: Float64Array | number[];
    groups?: number[];
    featureGroups?: number[];
    blocks?: number[];
    axis?: Float64Array | number[];
    XTarget?: { data: Float64Array; rows: number; cols: number };
    foldIds?: number[];
    /** Methods ABI 2.28: the measured value of each training row (the external d of EPO), in row order. */
    externalParameter?: Float64Array | number[];
    draws?: readonly (Float64Array | readonly number[])[];
  };
}

/** Spectra on a declared axis. X and axis are binary64: a Float64Array or JS numbers (nothing is coerced). */
export interface N4mSpectra {
  /** One unique, non-empty ID per row, in row order. */
  sampleIds: string[];
  /** Row-major values (sampleIds.length x axis.length), or one row per sample. */
  X: Float64Array | readonly number[] | readonly (readonly number[])[];
  /** One finite coordinate per column. */
  axis: Float64Array | readonly number[];
  /** Unit label of the axis, for example 'nm' or 'cm-1'. */
  axisUnit: string;
  /** Column names, as in N4mRoleDataset. */
  featureNames?: string[];
  /** Named per-sample inputs, routed by Methods to the steps that declare them. */
  rowInputs?: N4mRowInputs;
}

/** One value per sample, keyed by sample ID: the spectra sampleIds, in the same order. */
export interface N4mRowValues {
  sampleIds: readonly string[];
  values: Float64Array | readonly number[];
}

export interface N4mRowInputs {
  /**
   * The Methods `external_parameter` input (ABI 2.28): the measured value of each sample, the
   * external d of EPO, at fit and at transform. A misaligned input is refused, never reordered.
   */
  externalParameter?: N4mRowValues;
}

export interface N4mFitRowInputs extends N4mRowInputs {
  sampleWeight?: N4mRowValues;
  groups?: { sampleIds: readonly string[]; values: readonly number[] };
  foldIds?: { sampleIds: readonly string[]; values: readonly number[] };
}

export interface N4mTargetDomain {
  alignment: 'paired' | 'independent';
  sampleIds: readonly string[];
  values: { data: Float64Array; rows: number; cols: number };
}

export interface N4mOrderedDraws {
  sampleIds: readonly string[];
  values: readonly (Float64Array | readonly number[])[];
}

/** The `component_scores` result of a projection (N4mRolePipeline.componentScores). */
export interface N4mComponentScores {
  name: 'component_scores';
  /** The input sample IDs, in input order. */
  sampleIds: string[];
  /** Row-major scores, rows x cols. */
  values: Float64Array;
  rows: number;
  cols: number;
  /** The Methods output order of each column, from 1 (not a spectral coordinate). */
  axis: Float64Array;
  axisUnit: 'component index';
  axisProvenance: 'One-based output order';
}

export interface N4mTrainingSpectra extends N4mSpectra {
  y?: N4mRoleTrainingDataset['y'];
  rowInputs?: N4mFitRowInputs;
  targetDomain?: N4mTargetDomain;
  orderedDraws?: N4mOrderedDraws;
  /** Column operands accompany the declared spectra axis. */
  fitInputs?: Pick<NonNullable<N4mRoleTrainingDataset['fitInputs']>, 'featureGroups' | 'blocks'>;
}

/** The Methods fact that gives one transformer or selector its output axis. */
export interface N4mSpectralAxisStep {
  /** Recipe step index. */
  step: number;
  methodId: string;
  /** `column_aligned`: output column j keeps input position j; `owner_fit_result`: the state publishes `axis`. */
  basis: 'column_aligned' | 'owner_fit_result';
  /** The state's `fit_axis` (and `fit_axis_unit`, when published) matched the input axis. */
  fitAxisVerified: boolean;
  /**
   * Input columns that `fit_axis_columns` names: every one, or a subset (for example a resampler
   * crop). Unnamed columns are not checked; null when the step does not take the axis.
   */
  fitAxisCoverage: 'all_columns' | 'partial' | null;
}

export interface N4mTransformedSpectra {
  /** The input sample IDs, in input order. */
  sampleIds: string[];
  X: Float64Array;
  rows: number;
  cols: number;
  /** Output coordinates, read from Methods (never computed by Core). */
  axis: Float64Array;
  axisUnit: string;
  axisSteps: N4mSpectralAxisStep[];
}

export type N4mRolePrediction =
  | { data: number[]; rows: number; cols: number }
  | { labels: (string | number)[]; rows: number };

export interface N4mRoleCapability {
  token: string;
  methodId: string;
  roles: string[];
  nodeKinds: string[];
  parameters: string[];
}

/**
 * A fitted recipe of n4m role steps, portable as N4ME states. The recipe runs in the native
 * Methods role pipeline (ABI 2.14); this class reads and writes the envelope.
 */
export class N4mRolePipeline {
  readonly recipe: N4mRoleRecipe;
  readonly nFeatures: number;
  /** Fitted input column names, in order (undefined: positional input). */
  readonly featureNames: string[] | undefined;
  /** The fitted `@nirs4all/methods` RolePipeline (transform, decisionFunction, predictProba, stepsInfo). */
  readonly pipeline: unknown;
  static fit(recipe: N4mRoleRecipe, dataset: N4mRoleTrainingDataset, options?: { methods?: unknown }): Promise<N4mRolePipeline>;
  static fromJSON(source: string | N4mTrainedPipelineEnvelope, options?: { methods?: unknown }): Promise<N4mRolePipeline>;
  /** The envelope; a state embedding training rows is refused unless `allowTrainingRows` is set. */
  toJSON(options?: { allowTrainingRows?: boolean } | string): N4mTrainedPipelineEnvelope;
  predict(dataset: N4mRoleDataset): N4mRolePrediction;
  /**
   * Fits on typed spectra. The axis reaches the steps whose Methods manifest declares the `axis`
   * fit input; the fit axis and unit are kept in memory only (not in the envelope).
   */
  static fitSpectra(
    recipe: N4mRoleRecipe,
    spectra: N4mTrainingSpectra,
    options?: { methods?: unknown; output?: 'spectra' | 'component_scores' },
  ): Promise<N4mRolePipeline>;
  /**
   * Transforms typed spectra and labels the output with the axis and unit that Methods states.
   * After fitSpectra the input must be on the fit axis and unit. A restored (or untyped-fitted)
   * pipeline is refused unless Methods state proves every output axis value and the output unit.
   * Steps whose coordinates come from their fitted state need `RolePipeline.exportState` in the
   * Methods runtime (checked at run time) and a state that publishes `fit_axis`.
   */
  transformSpectra(spectra: N4mSpectra): N4mTransformedSpectra;
  /**
   * Component scores of held-out spectra when the last transformer projects onto components
   * (for example the LVSE / GCU spectral encoding role), after
   * `fitSpectra(..., { output: 'component_scores' })` (it records the fit axis).
   */
  componentScores(spectra: N4mSpectra): N4mComponentScores;
  retrain(dataset: N4mRoleTrainingDataset, options?: { methods?: unknown }): Promise<N4mRolePipeline>;
  dispose(): void;
}

/** Methods estimators usable as role recipe steps, read from the Methods manifest. */
export function n4mRoleCapabilities(options?: { methods?: unknown }): Promise<N4mRoleCapability[]>;
export { dataset, MultimodalPredictor } from './multimodal.js';
export { generate, tune, NativeTuningResult, loadTuning } from './tuning.js';
export { tuneBrowser, loadBrowserTuning, BrowserTuningResult } from './browser-tuning.js';
export type { BrowserTuneOptions } from './browser-tuning.js';
export type { GenerateOptions, GenerationConstraints, TuneOptions } from './tuning.js';
export { CalibratedWorkflow, calibrate, predictCalibrated, conformalMetrics, exportCalibrated, loadCalibrated, calibratePredictions, applyCalibration, ConformalRows, ConformalOptions } from './conformal.js';
export type { PublicDatasetRecord, PublicDataset, MultimodalOptions, MultimodalPrediction } from './multimodal.js';

export { robustness } from './robustness.js';

export { N4aContainer, inspectN4aBytes, openN4aContainer, predictN4aNative, produceN4aNative, retrainN4aNative, writeN4aContainer, writeN4aStream } from './n4a.js';
export { inspectN4aContainer, N4aInspectionSession } from './n4a-inspection.js';
export { writeOnnxLinear, inspectOnnxLinear, predictOnnxLinear } from './onnx-linear.js';
export type { OnnxLinearAxes, OnnxLinearInput, OnnxLinearInspection, OnnxLinearOrt, OnnxLinearPrediction } from './onnx-linear.js';
export type { N4aInspectionDocument, N4aInspectionPort, N4aInspectionArtifact, N4aOwnerPreview } from './n4a-inspection.js';
export type { N4aBytes, N4aChunkStream, N4aContainerView, N4aMemberBytes, N4aMemoryOptions, N4aOpenOptions, N4aPrediction, N4aProduction, N4aRuntimeOptions, N4aRandomAccessSource, N4aSink, N4aSource, N4aTrainOptions, N4aView, N4aWriteOptions, N4aWriteReceipt, N4aWriteResult, PredictN4aOptions, ProduceN4aOptions } from './n4a.js';

export { predictMultimodalArchive } from './multimodal-archive.js';

export { openWorkspace } from './workspace.js';
export { nativeWorkspace, nativeWorkspaceCapabilities, openWorkspaceExperiment } from './native-workspace.js';
export type {
  NativeWorkspaceOptions, NativeWorkspaceResponse, NativeWorkspaceCapabilities,
  NativeWorkspaceExperiment, NativeWorkspaceExperimentView,
} from './native-workspace.js';
export type { WorkspaceExperimentEvidence, WorkspaceSnapshot } from './workspace.js';
export {
  openProcedureChartResults, replayProcedureCharts, reproduceProcedureChartResults,
  runProcedureCharts, sealProcedureChartResults, validateProcedureChartRecord,
} from './procedure-charts.js';
export type {
  ProcedureChartInput, ProcedureChartOptions, ProcedureChartRecipe, ProcedureChartResults, ProcedureChartRun,
  ProcedureChartRuntime, ProcedureChartSource,
} from './procedure-charts.js';
export { NativePipeline, runPipeline } from "./native-pipeline.js";
export { PipelineRuns, FittedModel, runPipelines, pipelineResults, pipelineModel, pipelineSave, pipelineTransform, pipelineExplain, loadModel, transfer, trainedOn, trainingColumns, expandRecipe, recipeKeywords, calibratePipeline, predictIntervals, pipelineRobustness, changeSpectra, robustnessReport } from "./pipeline-functions.js";
export type { ResultRow, ResultRequest, CalibrationOptions, SpectraScenario, RobustnessOptions, PredictedCase, PredictedPoints } from "./pipeline-functions.js";

export { NativeMultimodal, runMultimodal } from "./native-multimodal.js";

export type { NativePipelineStep, NativePipelineRecipe, NativePipelineOptions, NativeStackRecipe, NativeStackRequest, PipelineAggregate, PipelineFold } from "./native-pipeline.js";
export type { NativeSourcePolicy } from "./native-multimodal.js";
export type { BrowserNativeDatasetRecord, BrowserNativeStep, BrowserNativeRecipe, BrowserNativePipelineOptions } from "./browser-native-pipeline.js";
