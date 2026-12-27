/** Rows after rows, as Core gives them. */
export interface Rows { rows: number; cols: number; values: Float64Array }
export type Predicted = ArrayLike<number> | readonly ArrayLike<number>[];
type Later<T> = T | Promise<T>;
export interface FitInfo { seed: number; weights?: number[]; classes?: number[]; task: 'regression' | 'classification' | 'transformation' }

/** The functions of a model or of a transformation: see docs/host_programs.md. */
export interface ControllerFunctions<State = any> {
  fit?(x: Rows, y: Rows | null, params: any, info: FitInfo): Later<State>;
  predict?(state: State, x: Rows): Later<Predicted>;
  predictProba?(state: State, x: Rows): Later<readonly ArrayLike<number>[]>;
  transform?(state: State, x: Rows): Later<Predicted>;
  task?: 'regression' | 'classification' | readonly ('regression' | 'classification')[];
  multiOutput?: boolean;
  weights?: boolean;
  params?: Record<string, unknown>;
  /** How many columns `transform` gives, for `pipelineColumns`. */
  columns?: ColumnCount | ((params: any) => ColumnCount);
}
/** Without `columns`: as many as the step receives. */
export interface ColumnCount { form: 'exact' | 'at_most'; columns?: number }
export interface Controller extends ControllerFunctions { task: ('regression' | 'classification')[] }
export function controller(functions: ControllerFunctions): Controller;

/** Run the models of JavaScript for a recipe of any language: Core starts it in Node.js. */
export function serve(): Promise<void>;
