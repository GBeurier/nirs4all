/** Rows after rows, as Core gives them. */
export interface Rows { rows: number; cols: number; values: Float64Array }
export type Predicted = ArrayLike<number> | readonly ArrayLike<number>[];
type Later<T> = T | Promise<T>;
export interface RowInfo {
  seed: number;
  classes?: number[];
  sample_ids: string[];
  metadata: Record<string, (string | number | boolean | null)[]>;
  groups?: number[] | string[];
  axis: [string, number[]] | null;
}
export interface FitInfo extends RowInfo { weights: number[] | null; task: 'regression' | 'classification' | 'transformation' }

/** The functions of one operator, see docs/host_programs.md. */
export interface ControllerFunctions<State = any> {
  fit?(x: Rows, y: Rows | null, params: any, info: FitInfo): Later<State>;
  predict?(state: State, x: Rows, info: RowInfo): Later<Predicted>;
  predict_proba?(state: State, x: Rows, info: RowInfo): Later<readonly ArrayLike<number>[]>;
  transform?(state: State, x: Rows, info: RowInfo): Later<Predicted>;
  split?(x: Rows, y: Rows | null, params: any, info: RowInfo): Later<readonly { train: number[]; validation: number[] }[]>;
  keep?(state: State, x: Rows, y: Rows | null, info: RowInfo): Later<ArrayLike<boolean>>;
  metadata_only?: boolean;
  retains_training_rows?: boolean;
  task?: 'regression' | 'classification' | readonly ('regression' | 'classification')[];
  multi_output?: boolean;
  weights?: boolean;
  params?: Record<string, unknown>;
  /** How many columns `transform` gives, for `pipeline_columns`. */
  columns?: ColumnCount | ((params: any) => ColumnCount);
}
/** Without `columns`: as many as the step receives. */
export interface ColumnCount { form: 'exact' | 'at_most'; columns?: number }
export interface Controller extends ControllerFunctions { task: ('regression' | 'classification')[] }
export function controller(functions: ControllerFunctions): Controller;

/** What a metric receives of one target: a list of numbers. With several targets, one list for each row. A class is its place in the
 * classes of the run, whose names are in `info.class_names`, a list for each target. */
export type MetricRows = any;
export type MetricFunction = (measured: MetricRows, predicted: MetricRows, params: any, info: { class_names: string[][] }) => number;
/** A metric of yours, wherever a recipe or `score` names one: a function, an object with such a function in `score`, or a class of
 * these objects, which the host makes with the `params` of the step. `selection.direction` says whether the best value is the
 * smallest. */
export type Metric = MetricFunction | { score: MetricFunction } | (new (params: any) => { score: MetricFunction });

/** Run the models of JavaScript for a recipe of any language: Core starts it in Node.js. */
export function serve(): Promise<void>;
