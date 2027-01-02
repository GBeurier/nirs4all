// The objects of the results. Core filters, ranks, scores and draws: each method that asks gives a promise.
import type {
  Answer, AuditOptions, CalibrationOptions, Contents, Data, ExplainOptions, Explanation, Names, Recipe, RowTable, Selector, Step, Targets,
} from './index.js';
import type { Metric } from './host.js';

/** The arguments of a method: the first ones in their order, and any others in one record at the end, as
 * `top(5, { each: 'dataset' })` or `top({ n: 5 })`. */
export type Given<Order extends readonly string[], Options> = ({} extends Options ? [options?: Options] : [options: Options])
  | (Order extends readonly [infer First extends keyof Options, ...infer More extends readonly string[]]
    ? [value: Options[First], ...more: Given<More, Omit<Options, First>>] : never);
/** One value or several. */
export type Several<T = string> = T | readonly T[];

export type Column = Float64Array | (string | null)[] | (boolean | null)[];
/** A table by columns. A missing number is `NaN`, and another missing value is null. */
export class Table implements Iterable<Record<string, any>> {
  readonly name: string;
  /** The number of rows. */
  readonly rows: number;
  /** One array for each name, as `table.columns['test.rmse']`. */
  readonly columns: Record<string, Column>;
  /** What to know before the table is read. The console shows it too. */
  readonly notes: readonly string[];
  /** One record for each row. */
  [Symbol.iterator](): IterableIterator<Record<string, any>>;
}

/** Limits are included. */
export interface Limits { min?: number | string; max?: number | string }
/** A value, several, a pattern as `SNV*`, limits, or null for a field without a value. */
export type Condition = string | number | boolean | null | Limits | readonly (string | number | boolean | null)[];
/** Conditions by field of a model. `params`, `choices` and `scores` take a record by name. */
export type ModelConditions = Record<string, Condition | Record<string, Condition>>;

export interface ScoreUnit {
  unit?: 'scan' | 'sample'; target?: string;
  /** One output of models that have several. */
  output?: string;
}
export interface Averaging {
  /** The metadata columns that name a sample. Those that the run declares, when absent. */
  by?: Several; method?: 'mean' | 'median' | 'vote';
  /** Leave out the scans that are far from the others of their sample, by a test at `outlier_level`. */
  exclude_outliers?: boolean; outlier_level?: number;
  /** The metadata column that says how much each scan counts. */
  weights?: string;
}
type AveragingOrder = ['by', 'method', 'exclude_outliers', 'outlier_level', 'weights'];
/** `test`, `cv`, `cv_mean`, `validation`, `train` or `new`. */
export type Partition = string;
export interface PredictionsChoice {
  partition?: Several<Partition>;
  /** `refit`, `average`, `weighted_average` or a fold. */
  predictor?: string;
}
export interface Each {
  /** A line for each `target`, `class` or `fold`. */
  each?: Several;
}
export interface ChartOptions {
  /** The path of a picture: `.svg`, `.png`, or `.pdf` and `.html` with a renderer. */
  file?: string;
  /** Give the text of the picture in place of its description. */
  format?: 'svg' | 'html';
  /** A function of a module that draws the description, as `javascript:./draw.js#bars`. Node.js only. */
  renderer?: string | Step;
  [option: string]: unknown;
}
interface Charted {
  /** The description of a chart, as `measured_predicted`. With `format`, the text of its picture, and with `file` the path of
   * the picture. */
  chart(name: string, options?: ChartOptions & { file?: undefined; format?: undefined }): Promise<Answer>;
  chart(name: string, options: ChartOptions): Promise<string>;
  chart(name: string, file: string, options?: ChartOptions): Promise<string>;
}

export interface PredictOptions {
  sample_ids?: Names;
  /** `refit`, `average`, `weighted_average` or the name of a fold. The last three need `run` with `keep_models: 'all'`. */
  predictor?: string;
}
export interface RetrainOptions {
  /** `full` runs the whole recipe with its folds, and `model` the steps and the parameters of this model alone, without variants
   * or search. Both give `Results`. `transfer` keeps the fitted steps, fits the last model and gives a `Model`. */
  mode?: 'full' | 'model' | 'transfer';
  /** The model that takes the place of the last one of a transfer. */
  new_model?: Recipe; random_state?: number | bigint;
}
export type CalibrateOptions = CalibrationOptions & {
  selector?: Selector;
  /** The path of a new `.n4a` file with the model and its calibration, or true for its bytes. */
  archive?: string | true;
};
export type RobustnessOptions = AuditOptions & { random_state?: number; training?: Data; sources?: Several; operands?: unknown };

/** What a fitted model does, for a `Model` and for the best one of `Results`. It needs a model that was fitted on all the training rows. */
interface Fits {
  /** Predict new rows. A dataset with measured values gives the scores too. */
  predict(data: Data, ...options: Given<['sample_ids', 'predictor'], PredictOptions>): Promise<Predictions>;
  /** The rows after the fitted steps, as each model of the recipe reads them, or after the one that `step` names. */
  transform(data: Data, ...options: Given<['step', 'sample_ids'], { step?: string; sample_ids?: Names }>): Promise<RowTable[]>;
  /** How much each column counts in the predictions. */
  explain(data: Data, options?: ExplainOptions): Promise<Explanation>;
  /** Train again on new data: `Results`, or a `Model` after a transfer. */
  retrain(data: Data, options: RetrainOptions & { mode: 'transfer' }): Promise<Model>;
  retrain(data: Data, options?: RetrainOptions & { mode?: 'full' | 'model' }): Promise<Results>;
  /** Intervals or class sets, from measured rows that the model never saw. */
  calibrate(data: Data, options: CalibrateOptions & { archive: true }): Promise<Uint8Array>;
  calibrate(data: Data, options?: CalibrateOptions): Promise<Answer>;
  /** The errors of the model when its spectra change. */
  robustness(data: Data, scenarios?: string | Answer | readonly Answer[], options?: RobustnessOptions): Promise<Answer>;
  /** Write the `.n4a` file of the model with its recipe, and give its path. Without `contents`, the file holds no data of the
   * laboratory. */
  export(path: string, ...options: Given<['contents'], { contents?: Contents }>): Promise<string>;
  /** Without a path, the bytes of the file. */
  export(path?: undefined, ...options: Given<['contents'], { contents?: Contents }>): Promise<Uint8Array>;
  /** Write the fitted model alone, without the steps before it. `fold` names the model of one fold, which `run` keeps with
   * `keep_models: 'all'`. */
  export_model(path: string, ...options: Given<['fold'], { fold?: string }>): Promise<string>;
  /** Without a path, its bytes. */
  export_model(path?: undefined, ...options: Given<['fold'], { fold?: string }>): Promise<Uint8Array>;
}

export interface AddOptions {
  /** The name of the model. */
  name?: string; partition?: Partition;
  /** The dataset of the samples, when the results have several. */
  dataset?: string;
  /** Published scores, as `{ 'test.rmse': 0.31 }`. */
  scores?: Record<string, number>;
}
/** The answer of `run`, or what a folder, a file or a workspace holds. `best`, `warnings`, `notices` and `random_state` are there at
 * once, and each table is a promise.
 *
 *     const result = await run(recipe, data);
 *     console.log(result.best.name, await result.best.score('test.rmse'));
 *     for (const row of await result.models.top(5).table()) console.log(row.name, row['cv.rmse']);
 *     await result.save('wheat'); */
export class Results {
  private constructor();
  /** All the models, without the base models of a stack. */
  readonly models: Models;
  /** The model that the run chose. Results that were put together have no choice: this throws, and `models.top(1)` ranks them. */
  readonly best: Model;
  /** One line for each run. */
  readonly runs: Promise<Table>;
  /** One line for each dataset, with its best model. */
  readonly datasets: Promise<Table>;
  /** What failed, at which stage and why. */
  readonly failures: Promise<Table>;
  /** The trials of the searches. */
  readonly searches: Promise<Table>;
  /** What the methods chose inside each fit. */
  readonly choices: Promise<Table>;
  /** Which samples each fold learned and predicted. */
  readonly fold_samples: Promise<Table>;
  readonly warnings: string[];
  /** What Core set because the recipe did not, and the paths of its pictures. */
  readonly notices: string[];
  /** The seed of the run. */
  readonly random_state: number | bigint | null;
  /** The rows after the steps of a recipe without a model, in a list for each of several runs. Otherwise null. */
  readonly transformed: Answer[] | Answer[][] | null;
  /** One `Results` from these ones and from others, to rank their models together. */
  join(others: Several<Results>): Promise<Results>;
  /** New results with the predictions of another program beside the run. They are joined by the names of the samples, then scored,
   * ranked and drawn as the others. With `scores` alone, `predictions` is null. */
  add(predictions: Predictions | null, ...options: Given<['name', 'partition', 'dataset', 'scores'], AddOptions>): Promise<Results>;
  /** Check the predictions. `threshold` is the share of missing predictions that is accepted. */
  validate(...options: Given<['threshold', 'raise_on_failure'], { threshold?: number; raise_on_failure?: boolean }>): Promise<Answer>;
  /** What a person reads first. */
  text(): Promise<string>;
  /** Write the results and the models in a folder, or in one file with the suffix `.zip`. `open_results` reads both. With `.html`, it is a
   * page to read. */
  save(path: string): Promise<string>;
  /** On a page, the bytes of each file of the folder by its name. There, `save('wheat.html')` gives the bytes of the page to read. */
  save(): Promise<Record<string, Uint8Array>>;
  /** Free the memory and the temporary files. */
  close(): void;
}
export interface Results extends Fits {}

export interface CompareOptions {
  /** The id of a model, or `all` for each pair. The best model, when absent. */
  reference?: string; score?: string;
  test?: 'bootstrap' | 't' | 'wilcoxon' | 'corrected_t' | 'mcnemar' | 'friedman'; adjust?: 'holm' | 'bh' | 'none';
  /** The metadata column of the independent groups. */
  group?: string;
  /** The level of the intervals. */
  level?: number; random_state?: number;
}
export interface SummaryOptions { each?: Several; scores?: Several; folds?: boolean; level?: number }
export interface ConsensusOptions { by?: string; over?: string; method?: 'borda' | 'copeland' | 'geometric_mean' }
export interface Written { caption?: string; label?: string; digits?: number }
/** A selection of models. `filter`, `sort`, `top`, `score_on` and `average_scans` give a new one, ask nothing and apply in the order of
 * the calls.
 *
 *     const few = result.models.filter({ preprocessings: 'SNV*', params: { n_components: { max: 10 } } }).sort('test.rmse');
 *     for await (const model of few) console.log(model.name, model.params);
 *     console.log(await few.length); */
export class Models implements AsyncIterable<Model> {
  private constructor();
  /** Keep the models whose fields have these values. */
  filter(conditions: ModelConditions): Models;
  /** Order the models by a score, as `test.rmse`, the best first. Without `by`, by the score that chose. */
  sort(...options: Given<['by', 'descending'], { by?: string; descending?: boolean }>): Models;
  /** The `n` best models, or the `n` best for each value of the fields `each`. */
  top(...options: Given<['n', 'by', 'each'], { n: number; by?: string; each?: Several }>): Models;
  /** The model with this id, or at this place from 0. */
  get(model: string | number): Promise<Model>;
  /** Count the scores by scan or by sample, on one target, or on one output. */
  score_on(...options: Given<['unit', 'target', 'output'], ScoreUnit>): Models;
  /** Join the scans of each sample before the scores. */
  average_scans(...options: Given<AveragingOrder, Averaging>): Models;
  /** The number of models. */
  readonly length: Promise<number>;
  [Symbol.asyncIterator](): AsyncIterableIterator<Model>;
  /** One line for each model. `columns` names fields of a model and scores. */
  table(...options: Given<['columns', 'offset', 'limit'], { columns?: readonly string[]; offset?: number; limit?: number }>): Promise<Table>;
  /** The predictions of these models. Without `partition`, those that chose the model. */
  predictions(...options: Given<['partition', 'predictor'], PredictionsChoice>): Predictions;
  /** The errors of the models on each sample. */
  sample_errors(...options: Given<['partition'], { partition?: Partition }>): Promise<Table>;
  /** All the scores. */
  scores(...options: Given<['each'], Each>): Promise<Table>;
  /** One line for each fold of each model. */
  folds(): Promise<Table>;
  /** Compare the models with a reference on the samples that they share. */
  compare(...options: Given<['reference', 'score', 'test', 'adjust', 'group', 'level', 'random_state'], CompareOptions>): Promise<Table>;
  /** Count, mean, deviation, quartiles and limits of the scores for each group of models. */
  summary(...options: Given<['each', 'scores', 'folds', 'level'], SummaryOptions>): Promise<Table>;
  /** One rank of the recipes over several datasets. */
  consensus(...options: Given<['by', 'over', 'method'], ConsensusOptions>): Promise<Table>;
  /** The usual table of a calibration, in the words of `nirs` or of `ml`. */
  report(...options: Given<['vocabulary'], { vocabulary?: 'nirs' | 'ml' }>): Promise<Table>;
  /** The best different chains of preprocessing, as steps for a recipe. */
  top_preprocessings(...options: Given<['n', 'by', 'exclude'], { n?: number; by?: string; exclude?: Several }>): Promise<any[]>;
  /** The seconds of each step and fold. */
  timings(): Promise<Table>;
  /** Where each model comes from, and the versions. */
  provenance(): Promise<Table>;
  /** Write a table: `table`, `report`, `summary`, `compare`, `consensus`, `scores` or `folds`, with the options of this method. The suffix of
   * `path` gives the format: csv, parquet, md, tex, html or json. The answer is the path, and on a page the bytes. */
  save(path: string, what?: string, options?: Written & Record<string, unknown>): Promise<string | Uint8Array>;
  save(path: string, options: Written & { what?: string } & Record<string, unknown>): Promise<string | Uint8Array>;
  /** What a person reads first. */
  text(): Promise<string>;
}
export interface Models extends Charted {}

/** One model: of a run, or of its file. Its fields are there at once, and one that it does not have is null.
 *
 *     const model = await result.models.get(0);
 *     console.log(model.name, model.params, await model.score('test.rmse'));
 *     await model.export('model.n4a');
 *     console.log(await (await load_model('model.n4a')).predict(rows)); */
export class Model {
  private constructor();
  readonly id: string;
  readonly name: string;
  /** The class of the model. */
  readonly operator: string;
  /** The steps before the model, as one text. */
  readonly preprocessings: string;
  /** The same steps, each one with its name, its operator and its parameters. */
  readonly steps: Answer[];
  readonly branch: string | null;
  /** The source of the data, when the model reads one of several. */
  readonly source: string | null;
  /** The group of samples of a model that is fitted for each group. */
  readonly group: string | null;
  /** The parameters, with those that a search found. */
  readonly params: Record<string, any>;
  readonly refit_params: Record<string, any> | null;
  /** The choices of the recipe that made this variant. */
  readonly choices: Record<string, any>;
  readonly dataset: string;
  /** The id of the run. */
  readonly run: string;
  readonly recipe_id: string;
  readonly task: string;
  /** What the model is for: a candidate, or the input of another one. */
  readonly role: string;
  /** The stacks that read this model. */
  readonly input_of: string[] | null;
  readonly targets: Target[];
  /** Whether the model was fitted on all the training rows. */
  readonly refitted: boolean;
  /** Whether the run chose this model. */
  readonly chosen: boolean;
  readonly selected_by: string | null;
  /** The metric of the selection, as `rmse`. */
  readonly metric: string | null;
  readonly state: string;
  /** Why a fit failed. */
  readonly error: string | null;
  /** The duration of the fits. */
  readonly seconds: number | null;
  readonly n_features: number | null;
  /** The number of samples that the fit of this model read, and of those that the run took out. */
  readonly n_train: number | null;
  readonly n_excluded: number | null;
  readonly seed: number | bigint | null;
  /** What the search of the parameters found. */
  readonly search: Answer | null;
  /** The names of the classes, or null. With several targets, one list for each. */
  readonly classes: string[] | (string[] | null)[] | null;
  /** The base models of a stack. */
  readonly inputs: Models;
  /** One score, as `test.rmse`. Without a name, the score that chose the model. Or a metric of yours: a function of the measured and the
   * predicted values, or an object with such a function in `score`. `NaN` when there is none. */
  score(score?: string | Metric | Step | null, ...options: Given<['partition'], { partition?: Partition }>): Promise<number>;
  /** All the scores of the model. */
  scores(...options: Given<['each'], Each>): Promise<Table>;
  /** The predictions of the run. */
  predictions(...options: Given<['partition', 'predictor'], PredictionsChoice>): Predictions;
  /** One line for each fold. */
  folds(): Promise<Table>;
  /** The seconds of each step and fold. */
  timings(): Promise<Table>;
  /** The line of this model in the usual table of a calibration, and its statistics on each partition. */
  report(...options: Given<['vocabulary'], { vocabulary?: 'nirs' | 'ml' }>): Promise<{ scores: Table; partitions: Table }>;
  /** The same model with other scores: see `Models.score_on`. */
  score_on(...options: Given<['unit', 'target', 'output'], ScoreUnit>): Model;
  /** The same model with its scans joined by sample: see `Models.average_scans`. */
  average_scans(...options: Given<AveragingOrder, Averaging>): Model;
  /** What a person reads first. */
  text(): Promise<string>;
}
export interface Model extends Fits, Charted {}

export interface Target { name: string; unit: string | null; classes: string[] | null }
/** Numbers, or the names of classes. With several targets, one list for each name. */
export type Values = Column | Record<string, Column>;
/** The predictions of a run, of `predict`, or of another program. Each field is a promise. Core gives them all at once when the first one is
 * needed.
 *
 *     const predictions = result.best.predictions('test');
 *     console.log(await predictions.predicted, await predictions.score('rmse'));
 *     await predictions.filter({ metadata: { site: 'Montpellier' } }).table(); */
export class Predictions {
  private constructor();
  /** The number of rows. */
  readonly length: Promise<number>;
  /** The name of the sample of each row. */
  readonly sample_ids: Promise<string[]>;
  /** The names of the scans, when a sample has several. */
  readonly scan_ids: Promise<string[] | undefined>;
  /** Missing for a row without a target. */
  readonly measured: Promise<Values | undefined>;
  readonly predicted: Promise<Values>;
  /** Predicted minus measured. */
  readonly residuals: Promise<Values | undefined>;
  /** One column for each class. */
  readonly probabilities: Promise<Record<string, Float64Array> | undefined>;
  readonly classes: Promise<string[] | null>;
  readonly targets: Promise<Target[]>;
  /** The id of the model, or the one of each row when there are several. */
  readonly model: Promise<string | string[] | null>;
  /** The partition, or the one of each row when there are several. */
  readonly partition: Promise<string | string[] | null>;
  readonly fold: Promise<Column | undefined>;
  readonly group: Promise<Column | undefined>;
  /** The repetition of the folds, when they are drawn several times. */
  readonly repetition: Promise<Column | undefined>;
  /** The place of each row in the dataset, from 0. */
  readonly positions: Promise<Float64Array | undefined>;
  /** The number of scans behind each row after `average_scans`, and of those that it leaves out. */
  readonly n_scans: Promise<Float64Array | undefined>;
  readonly n_excluded: Promise<Float64Array | undefined>;
  /** The columns of the samples by name. */
  readonly metadata: Promise<Record<string, Column>>;
  /** A line for each row, target and coverage: `sample_ids`, `target`, `coverage`, `lower` and `upper`. */
  readonly intervals: Promise<Table>;
  /** A line for each class that the set of a sample holds: `sample_ids`, `coverage` and `class`. */
  readonly class_sets: Promise<Table>;
  /** The rows without a prediction, with the reason. */
  readonly unpredicted: Promise<{ sample_id: string; reason: string }[]>;
  /** What to know before these values are used. */
  readonly warnings: Promise<string[]>;
  /** Keep rows. `metadata` is a record of its columns. */
  filter(conditions: { sample_ids?: Condition; fold?: Condition; group?: Condition; metadata?: Record<string, Condition> }): Predictions;
  /** One prediction for each sample that has several scans. */
  average_scans(...options: Given<AveragingOrder, Averaging>): Predictions;
  /** The same predictions with values that were measured after them: in the order of the rows, or by the names of the samples, as
   * `{ 'leaf 1': 12.4 }`. */
  with_measured(values: Targets | Record<string, number | string> | ReadonlyMap<string, number | string>): Promise<Predictions>;
  /** One score of these rows, as `rmse`, or a metric of yours as for `Model.score`. */
  score(metric?: string | Metric | Step | null): Promise<number>;
  /** All the scores of these rows. */
  scores(...options: Given<['each'], Each>): Promise<Table>;
  /** `long` has a line for each sample and model, and `wide` a column for each model. */
  table(...options: Given<['layout'], { layout?: 'long' | 'wide' }>): Promise<Table>;
  /** Write the table in the format of the suffix: csv, parquet, md, tex, html or json. The answer is the path, and on a page the bytes. */
  save(path: string, ...options: Given<['layout', 'digits'], { layout?: 'long' | 'wide'; digits?: number }>): Promise<string | Uint8Array>;
  /** What a person reads first. */
  text(): Promise<string>;
}
export interface Predictions extends Charted {}

export interface PredictionsOptions {
  /** The names of the samples. A name that comes back is a sample with several scans. */
  sample_ids?: Names;
  /** The measured values, in the form of the predicted ones. */
  measured?: Targets;
  /** One column for each of `classes`. */
  probabilities?: readonly (readonly number[] | Float32Array | Float64Array)[]; classes?: Names;
  /** The names of several targets. */
  targets?: readonly string[];
  /** Columns of the samples by name. */
  metadata?: Record<string, ArrayLike<string | number | boolean | null>>;
  /** The name of the model. */
  name?: string;
}
/** Make `Predictions` from the values of another program, to score them, draw them or add them to results. With `probabilities`, `predicted`
 * can be null.
 *
 *     const mine = await predictions([12.1, 11.4], { sample_ids: ['leaf 1', 'leaf 2'], measured: [12.4, 11.9], name: 'my network' });
 *     console.log(await mine.score('rmse')); */
export function predictions(predicted: Targets | null, options?: PredictionsOptions): Promise<Predictions>;
/** Open what `Results.save` wrote, a folder or a zip file, or a `.n4a` file that holds results. A page gives the bytes of a `.n4a` file, or
 * those of each file of the folder by its name. */
export function open_results(path: string | Uint8Array | Record<string, Uint8Array>): Promise<Results>;
