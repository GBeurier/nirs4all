/** JSON transport shape; native IO validates the complete dataset contract. */
export interface BrowserNativeDatasetRecord {
  schema: 'nirs4all.dataset.v1' | 'nirs4all.dataset.v2';
  schema_version: 1 | 2;
  dataset: {
    schema: 'nirs4all.multimodal-dataset';
    schema_version: 1;
    name: string;
    sample_ids: string[];
    sources: object[];
    y: object | null;
    groups: object | null;
    partitions: object;
    target_names?: string[];
    task_type?: 'regression' | 'classification' | null;
    source_alignment?: 'strict' | 'left';
    target_mask?: object | null;
    independent_unit_ids?: string[];
    repetition_ids?: string[];
    metadata?: Record<string, (string | null)[]>;
  };
  origin_ids: string[];
  fold_ids: (string | null)[];
}

export interface BrowserNativeStep {
  method_id: string;
  role:
    | 'transformer'
    | 'selector'
    | 'regressor'
    | 'classifier'
    | 'sample_filter'
    | 'splitter'
    | 'augmenter'
    | 'procedure';
  params?: Record<string, unknown>;
  fit_inputs?: Record<string, unknown>;
  allow_training_rows_in_artifact?: boolean;
  augmentation_policy?: { sample_scope: 'train_only' | 'none'; feature_scope: 'train_only' | 'none' };
}
export interface BrowserNativeRecipe {
  steps: BrowserNativeStep[];
  candidates: Record<string, unknown>[];
}
export interface BrowserStackRecipe {
  method_id: string;
  bases: BrowserNativeStep[];
  inner_folds: number;
  ridge_lambda: number;
}
export interface BrowserOperands {
  metadata?: Record<string, Record<string, unknown>>;
  feature_ids?: string[];
  feature_groups?: Record<string, number>;
  axis?: { unit: string; coordinates: Record<string, number> };
  domains?: Record<
    string,
    {
      mode: 'paired' | 'independent';
      feature_ids: string[];
      rows: Record<string, number[]>;
      origins?: Record<string, string>;
    }
  >;
}
/** One fold by sample ID. A row may be validated by several folds or by none. */
export interface PipelineFold {
  fold_id: string;
  train_sample_ids: string[];
  validation_sample_ids: string[];
}
/** Scores by sample beside the scores by row, for repeated measurements. */
export interface PipelineAggregate {
  /** The metadata column that names the sample of each row; else `independent_unit_ids`. */
  column?: string;
  method?: 'mean' | 'median' | 'vote';
  /** Leave out the predictions far from the others of their sample. */
  exclude_outliers?: boolean;
}
export interface BrowserRuntimeOptions {
  /** The one source to read. Without it, a recipe in the DAG-ML DSL reads every source. */
  sourceId?: string;
  seed?: number;
  /** The number of default folds, or the folds of a pipeline as a list. */
  folds?: number | PipelineFold[];
  aggregate?: PipelineAggregate;
  /** A dataset with test rows, with the sources of the first one. The browser has no search, so no rows that score its trials. */
  testData?: unknown;
  runId?: string;
  dagMl?: unknown;
  methods?: unknown;
  io?: unknown;
  estimatorAdapter?: unknown;
  operands?: BrowserOperands;
  onTrainingAugmentation?: (
    receipt: import('./methods/n4m_estimator_controller.d.ts').TrainingAugmentationReceipt,
  ) => void;
}
export interface BrowserNativePipelineOptions extends BrowserRuntimeOptions {
  pipeline: BrowserNativeRecipe;
  predictionNames?: string[];
}
export interface BrowserOperation {
  schema: 'nirs4all.native-operation.v1';
  schema_version: 1;
  config: { source_id: string; pipeline: BrowserNativeRecipe };
  split: Record<string, unknown> | null;
  blocks: Array<{
    phase: string;
    sample_ids: string[];
    fold_id?: string | null;
    values?: number[][];
    outputs?: unknown[];
    mask?: { sample_ids: string[]; keep: boolean[] };
    validation?: { sample_ids: string[]; values: number[][] };
    [field: string]: unknown;
  }>;
}
export declare class BrowserNativePipeline {
  /** `sources` holds the schema of each source, when the pipeline reads several. */
  readonly config: { source_id: string; sources?: Record<string, unknown>[] } & ({ pipeline: BrowserNativeRecipe } | { stack: BrowserStackRecipe });
  readonly outcome: Record<string, unknown>;
  /** The warnings, the notices, the seeds and the searches of the run. */
  readonly run: { warnings: string[]; notices: string[]; [name: string]: unknown } | undefined;
  /** The record of the run, with its scores. */
  toNativeJSON(): string;
  export(): string;
  /** The bytes of the `.n4a` file, which every language reads, for a recipe in the DAG-ML DSL. */
  toBytes(): Promise<Uint8Array>;
  predict(value: BrowserNativeDatasetRecord, options?: BrowserRuntimeOptions): Promise<Record<string, unknown>>;
  retrain(value: BrowserNativeDatasetRecord, options?: BrowserRuntimeOptions): Promise<BrowserNativePipeline>;
  compare(query?: { variantId?: string; partition?: string }): import('./result-view.d.ts').NativeResultReport[];
  /** Dense rows. Masked targets are refused: a dense row has no mask. */
  predictions(query?: { variantId?: string; partition?: string; foldId?: string }): import('./result-view.d.ts').NativePredictionRow[];
}
export declare function runBrowserPipeline(
  value: BrowserNativeDatasetRecord,
  options: BrowserRuntimeOptions & { stack: BrowserStackRecipe },
): Promise<BrowserNativePipeline>;
export declare function runBrowserPipeline(
  value: BrowserNativeDatasetRecord,
  options: BrowserNativePipelineOptions & { predictionNames: string[] },
): Promise<BrowserOperation>;
export declare function runBrowserPipeline(
  value: BrowserNativeDatasetRecord,
  options: BrowserNativePipelineOptions & {
    pipeline: { steps: [...BrowserNativeStep[], BrowserNativeStep & { role: 'regressor' | 'classifier' }] };
    predictionNames?: never;
  },
): Promise<BrowserNativePipeline>;
export declare function runBrowserPipeline(
  value: BrowserNativeDatasetRecord,
  options: BrowserNativePipelineOptions,
): Promise<BrowserNativePipeline | BrowserOperation>;
export declare function loadBrowserPipeline(
  text: string,
  options?: BrowserRuntimeOptions,
): Promise<BrowserNativePipeline>;
export declare function predictBrowserPipeline(
  model: BrowserNativePipeline,
  value: BrowserNativeDatasetRecord,
  options?: BrowserRuntimeOptions,
): Promise<Record<string, unknown>>;
export interface ProcedureMatrix {
  sample_ids: string[];
  cols: number;
  x: number[] | Float64Array;
  axis?: number[] | Float64Array;
}
export declare function runBrowserNumericalProcedure(
  request: { source: ProcedureMatrix; sample_ids: string[]; operation: Record<string, unknown> },
  options?: BrowserRuntimeOptions,
): Promise<{ sample_ids: string[]; outputs: Record<string, unknown> }>;
