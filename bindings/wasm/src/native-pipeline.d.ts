import type { BrowserOperands, BrowserStackRecipe, PipelineAggregate, PipelineFold } from './browser-native-pipeline.js';
export type { PipelineAggregate, PipelineFold };

export interface NativePipelineStep { method_id: string; role: 'transformer' | 'selector' | 'regressor' | 'classifier'; params?: Record<string, unknown>; }
export interface NativePipelineRecipe { steps: NativePipelineStep[]; candidates: Record<string, unknown>[]; }
/** A DAG-ML DSL recipe with `n4m:<method_id>` operators. DAG-ML reads it unchanged. */
export interface DslTrainingRecipe {
  schema: 'dag-ml.pipeline-dsl.v1';
  dsl: unknown;
  generation?: { profile: string; seed?: number | null; entropy?: number };
  selection?: { metric: string; objective?: 'minimize' | 'maximize' };
  /** One search over the pipelines and the numeric parameters `model.<name>` of their models. */
  tuning?: {
    engine: 'n4m'; sampler?: string; pruner?: string; seed?: number; metric?: string; direction?: 'minimize' | 'maximize';
    n_trials?: number;
    space: Record<`model.${string}`, number[] | { type: 'int' | 'float'; low: number; high: number; step?: number; log?: boolean }>;
  };
  refit?: true;
}
export interface NativeStackRecipe extends BrowserStackRecipe {
  method_id: 'aom_pop.linear_ridge_stack' | 'models.ensembles.moment_stack';
  bases: (BrowserStackRecipe['bases'][number] & { role: 'regressor' })[];
}
export interface NativeStackRequest { stack: NativeStackRecipe; pipeline?: never; steps?: never; candidates?: never; }
export interface NativePipelineOptions { cli?: string; methodsLibrary?: string; sourceId?: string; runId?: string; io?: unknown; methods?: unknown; }
/** Without `method`, an affine pipeline is explained by its coefficients and another one by random orders of its columns. */
export interface ExplainOptions {
  method?: 'auto' | 'linear' | 'permutation' | 'kernel' | 'exact' | 'lime' | 'occlusion';
  /** What replaces the hidden columns. */
  baseline?: 'background' | 'mean' | 'interpolate';
  sample_indices?: number[]; background_indices?: number[]; n_background?: number;
  n_permutations?: number; n_coalitions?: number; seed?: number;
  lime_kernel_width?: number; lime_ridge?: number;
  group_width?: number; group_ranges?: [number, number][];
  /** A target or a class, by its index or its name. */
  output?: number | string; feature_names?: string[];
}
/** Node CPU host. The JSON record and the `.n4a` file contain the fitted states. */
export class NativePipeline {
  /** Presentation views: JSON.stringify works, and an integer above 2^53 is rounded. `toNativeJSON()` has the exact text. */
  readonly config: Record<string, unknown>;
  readonly outcome: Record<string, unknown>;
  /** The warnings, the notices, the seeds and the searches of the run. */
  readonly run: {
    warnings: string[]; notices: string[];
    /** The library and the version that ran each step of a language. */
    operators?: Record<string, { operator: string; library: string; version: string; program?: string }>;
    [name: string]: unknown;
  } | undefined;
  readonly options: NativePipelineOptions;
  toNativeJSON(): string;
  /** `metadata` gives the text columns that a branch by metadata reads. */
  predict(X: ArrayLike<number>[], options?: NativePipelineOptions & {sampleIds?: string[]; metadata?: Record<string, string[]>}): Promise<unknown>;
  /** A dataset holds the rows with their sources, names and metadata. A model that reads several sources needs it. */
  predict(dataset: object, options?: NativePipelineOptions): Promise<unknown>;
  /** SHAP values of the predictions, from Methods. The rows are given as for `predict`. */
  explain(X: ArrayLike<number>[] | object, options?: NativePipelineOptions & {sampleIds?: string[]; metadata?: Record<string, string[]>; explain?: ExplainOptions}): Promise<Record<string, unknown>>;
  /** The `.n4a` file, which every language reads, for a recipe in the DAG-ML DSL, or the JSON record under another suffix. */
  export(path: string): Promise<string>;
  retrain(data: unknown, options?: NativePipelineOptions & { operands?: BrowserOperands }): Promise<NativePipeline>;
  static load(nativeJson: string, options?: NativePipelineOptions): Promise<NativePipeline>;
}
/** One finished task of a run. `fold_id` is absent in the refit. */
export interface PipelineTask { node_id: string; phase: string; variant_id?: string; fold_id?: string; elapsed_ns?: number; folds_done: number; folds_total: number; }
/** `scoreData` is a dataset with the rows that score the trials of `tuning`, in place of folds: no model learns from them.
 * `calibrationData` is a dataset with the rows that calibrate the intervals of each trial, for a metric as
 * `conformal_mean_width`: they train and score nothing. `testData` is a dataset with test rows. All have the sources of `data`.
 * `searchCheckpoint` names a file that keeps the finished trials of `tuning`. A run that finds this file continues its search.
 * `nJobs` is the number of workers of the cross-validation, and -1 is one for each processor. The scores do not depend on it.
 * `checkpoint` names a file that keeps the finished folds: the same call goes on after a stop. `workspace` names the
 * folder of a workspace, created when it is absent, which keeps the run, also a failed one. `progress` receives each finished
 * task, and an error that it throws stops the run. */
export function runPipeline(data: unknown, recipe: (NativePipelineRecipe & { stack?: never }) | DslTrainingRecipe | NativeStackRequest, options?: NativePipelineOptions & { operands?: BrowserOperands; folds?: PipelineFold[]; scoreData?: unknown; calibrationData?: unknown; testData?: unknown; searchCheckpoint?: string; aggregate?: PipelineAggregate; nJobs?: number; checkpoint?: string; workspace?: string; progress?: (task: PipelineTask) => void }): Promise<NativePipeline>;
