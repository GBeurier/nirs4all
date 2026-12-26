// These functions run in the program of Core on Node.js. On a page, for a model that a page trained,
// or with the loaded `methods`, they run in the WebAssembly engine, and give `BrowserNativePipeline`
// models. A page reads a `.n4a` file from its bytes. It refuses what needs a folder or processes, and
// `pipelineExplain`, with the reason.
import type { DslTrainingRecipe, ExplainOptions, NativePipeline, NativePipelineOptions } from './native-pipeline.js';
import type { BrowserNativePipeline, BrowserOperands, PipelineAggregate, PipelineFold } from './browser-native-pipeline.js';

/** The path or the bytes of a `.n4a` file. */
export type ModelFile = string | Uint8Array;
/** A step of the recipe language, such as `{ model: { class: 'n4m:models.regularized.ridge' } }`. */
export type RecipeStep = string | Record<string, unknown>;
type Rows = ArrayLike<number>[] | object;
type RowNames = { sampleIds?: string[]; metadata?: Record<string, string[]> };

/** Several recipes on several datasets. The places `pipeline` and `dataset` start at 0. */
export class PipelineRuns {
  private constructor();
  readonly runIds: string[];
  /** The recipes whose operator failed in cross-validation. The others went on. */
  readonly failed: { pipeline: number; dataset: number; error: string; message: string }[];
  readonly warnings: string[];
  readonly options: NativePipelineOptions;
  toNativeJSON(): string;
}
/** Run each recipe on each dataset, and rank them together. `resultsPath` names a folder that gets one experiment for each run. */
export function runPipelines(
  datasets: { dataset: unknown; folds?: PipelineFold[]; operands?: BrowserOperands; aggregate?: PipelineAggregate; refit_scope?: unknown }[],
  recipes: DslTrainingRecipe[],
  options?: NativePipelineOptions & { nJobs?: number; checkpoint?: string; workspace?: string; resultsPath?: string },
): Promise<PipelineRuns>;

/** One scored row. `params` has the parameters of its model as written, and `best_params` those that the search of its fold chose. */
export interface ResultRow {
  run_id: string; variant_id: string; model_name: string; partition: string; fold_id: string | null; sample_ids: string[];
  params: Record<string, unknown>; best_params: Record<string, unknown> | null;
  /** Why the scores of a ranking have no common scale, as errors on several datasets. */
  rank_notice?: string | null; rank_score?: number | null;
  y_true?: (number | null)[] | (number | null)[][]; y_pred?: number[] | number[][]; y_proba?: number[][];
  [name: string]: unknown;
}
export interface ResultRequest {
  n?: number; metric?: string; partition?: string; scope?: 'cv' | 'folds' | 'refit'; group_by?: string | string[];
  ascending?: boolean; aggregate?: string; arrays?: boolean; filters?: Record<string, unknown>; naming?: string;
}
export interface PipelineStep {
  node: string; kind: string; name: string; operator: string; params: Record<string, unknown>; seed: number | null;
  branch: string | null; sources: string[] | null;
}
/** Rows after a step. The columns of the sources stand side by side in `values`. */
export interface StepTable {
  node: string; name: string | null; branch: string | null; sample_ids: string[]; values: (number | null)[][];
  sources: { name: string | null; columns: number; feature_names: (string | null)[] | null; unit: string | null; coordinates: number[] | null }[];
}
export interface ScoreDifference {
  first: Record<string, string | null>; second: Record<string, string | null>; dataset: string; partition: string; metric: string;
  first_score: number; second_score: number; difference: number; better: 'first' | 'second' | null; n_rows: number; n_units: number;
}
/** Each field of `by` stands beside these ones. */
export interface ScoreSummary {
  [field: string]: unknown; count: number; partition: string; rank: number;
  scores: Record<string, { count: number; mean: number | null; sd: number | null; min: number | null; max: number | null }>;
}
type Model = NativePipeline | BrowserNativePipeline;
type Results = Model | PipelineRuns;
/** Read the scored rows: the best ones by the validation score (`top`), or those with the values of `filters` (`query`). */
export function pipelineResults(object: Results, name?: 'top' | 'query', request?: ResultRequest): Promise<ResultRow[]>;
/** `best` is the selected model, `report` the table of the models, `models` the best row of each model name, `notes` the
 * warnings, the notices and the failed recipes, `validate` the scores that are not numbers. `classes` are those of the
 * final model, in the order of its probabilities. */
export function pipelineResults(object: Results, name: 'classes'): Promise<Array<string | number>>;
/** The steps of the final model before its models. A step of the kind `y_transform` is on the target. */
export function pipelineResults(object: Results, name: 'steps'): Promise<PipelineStep[]>;
/** Each pair of `rows`, named by filters, on the samples that both predict. `difference` is first minus second. */
export function pipelineResults(object: Results, name: 'compare', request: { rows: Record<string, string>[]; metric?: string; partition?: string; aggregate?: PipelineAggregate }): Promise<ScoreDifference[]>;
/** The mean and the spread of the scores of each branch, or of the rows with one value of the fields `by`. */
export function pipelineResults(object: Results, name: 'summary', request?: { by?: string[]; metrics?: string[]; partition?: string; scope?: 'cv' | 'folds' | 'refit'; filters?: Record<string, string> }): Promise<ScoreSummary[]>;
export function pipelineResults(object: Results, name: 'best' | 'report' | 'models' | 'notes' | 'validate', request?: ResultRequest): Promise<any>;
/** The final model of the pipeline that a row names, or one of `runIds`. Without it, the run of the best model. */
export function pipelineModel<T extends Results>(object: T, row?: string | { run_id?: string; variant_id?: string; model_id?: string; model_name?: string }): Promise<T extends Model ? T : NativePipeline>;
/** Save the results and the model of a run as an experiment, which a workspace imports. */
export function pipelineSave(model: NativePipeline, directory: string): Promise<Record<string, unknown>>;
/** New rows after the fitted steps of a model: as each model of the pipeline reads them, or as `step` gives them. `step` is
 * the name or the `node` of one of `pipelineResults(run, 'steps')`. */
export function pipelineTransform(model: Results | FittedModel | ModelFile, X: Rows, options?: NativePipelineOptions & RowNames & { step?: string }): Promise<{ tables: StepTable[]; warnings: string[] }>;
/** SHAP values of the predictions, in a `nirs4all.explanation.v1` record. */
export function pipelineExplain(model: Results | ModelFile, X: Rows, options?: NativePipelineOptions & RowNames & { explain?: ExplainOptions }): Promise<Record<string, unknown>>;

/** A model of one fit: the steps and the last model, without folds and scores. */
export class FittedModel {
  private constructor();
  readonly options: NativePipelineOptions;
  /** The bytes of its `.n4a` file, which every language reads. */
  toBytes(): Uint8Array;
  predict(X: Rows, options?: NativePipelineOptions & RowNames): Promise<Record<string, unknown>>;
  export(path: string): Promise<string>;
  /** Fit every step again. */
  retrain(dataset: unknown, options?: NativePipelineOptions): Promise<FittedModel>;
}
/** Read the `.n4a` file of a run or of one fit. `null` when another part of the ecosystem wrote it. */
export function loadModel(file: ModelFile, options?: NativePipelineOptions): Promise<Model | FittedModel | null>;
/** Keep the fitted steps of a model and fit its last model once on `dataset`, or `newModel` in its place. */
export function transfer(model: Results | FittedModel | ModelFile, dataset: unknown, options?: NativePipelineOptions & { newModel?: RecipeStep }): Promise<FittedModel>;
/** Whether a run trained on `dataset`: the same samples, names, values and partitions. */
export function trainedOn(model: Model, dataset: unknown): Promise<boolean>;
/** The columns of each source of `data`, from 0, that hold the bands of a training, in its order. A missing band is refused. */
export function trainingColumns(data: unknown, trained: unknown, options?: NativePipelineOptions): Promise<number[][]>;
/** The recipes that the generators of `recipe` stand for, without a run. `start` and `stop` are places from 0, the last one left out.
 * With `changes: true`, `first` has the steps of the first variant in words, and `changes` what each variant changes from it. */
export function expandRecipe(recipe: RecipeStep[], options?: { cli?: string; seed?: number; sample?: number; start?: number; stop?: number; changes?: boolean }): Promise<{ total_count: number; first?: string[]; variants: { value: RecipeStep[]; changes?: string[] }[]; [name: string]: unknown }>;
/** The words of the recipe language. */
export function recipeKeywords(options?: { cli?: string }): Promise<{ name: string; place: string; status: string; text: string }[]>;

export interface CalibrationOptions {
  /** 0.9 by default. */
  coverages?: number | number[];
  multiTargetPolicy?: 'marginal' | 'joint_max'; smallSamplePolicy?: 'error' | 'unbounded';
  /** Metadata columns: the larger independent unit of each row, and the groups with their own intervals. */
  unit?: string; groupBy?: string | string[]; trainingUnitIds?: string[];
}
/** Calibrate the intervals or class sets of a model on a labelled dataset that it never saw. With `archive`, the `.n4a` file `model` is written there with its calibration. */
export function calibratePipeline(model: Results | ModelFile, data: unknown, options?: NativePipelineOptions & CalibrationOptions & { partition?: string; archive?: string }): Promise<Record<string, any>>;
/** Intervals or class sets of the predictions, with their coverage when `data` has targets. A `.n4a` file that holds its calibration does not need `calibration`. */
export function predictIntervals(model: Results | ModelFile, data: unknown, calibration?: Record<string, any>, options?: NativePipelineOptions & { partition?: string }): Promise<Record<string, any>>;

/** A change of the spectra: a `kind` with its `severity`, or an augmentation `operator` of Methods. */
export interface SpectraScenario {
  id?: string; seed?: number; severity?: number; operator?: RecipeStep;
  kind?: 'spectral_noise' | 'spectral_offset' | 'spectral_slope' | 'spectral_scale' | 'spectral_shift';
}
export interface RobustnessOptions {
  /** `clean_frozen` keeps the model and the calibration. `structural_refit` fits the recipe again on `training`. */
  mode?: 'clean_frozen' | 'matched_recalibration' | 'structural_refit';
  partition?: string;
  /** Metadata columns: each part of the data has its own errors. */
  sliceBy?: string | string[];
  trainingIds?: string[];
  /** The result of `calibratePipeline`, or the dataset that calibrates with its options. */
  calibration?: Record<string, any> | (CalibrationOptions & { dataset: unknown; partition?: string });
}
/** Errors of a model on `data`, as it is and after each change of its spectra. */
export function pipelineRobustness(model: Results | ModelFile, data: unknown, scenarios: SpectraScenario[], options?: NativePipelineOptions & RobustnessOptions & { training?: unknown; sources?: string | string[]; operands?: BrowserOperands }): Promise<Record<string, any>>;
/** The datasets after one change of their spectra, for a model outside a recipe. Give together the datasets of one scenario: each row then has its own draw. */
export function changeSpectra(datasets: unknown[], scenario: SpectraScenario, options?: NativePipelineOptions & { sources?: string | string[] }): Promise<Record<string, any>[]>;
export interface PredictedPoints { sample_ids: string[]; values: number[][]; classes?: (number | string | boolean)[]; }
export interface PredictedCase { points: PredictedPoints; calibration?: PredictedPoints; }
/** The robustness report of a model outside a recipe, from its predictions of the datasets of `changeSpectra`. */
export function robustnessReport(data: unknown, reference: PredictedCase, scenarios: (PredictedCase & { scenario: SpectraScenario })[], options?: NativePipelineOptions & RobustnessOptions): Promise<Record<string, any>>;
