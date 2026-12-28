import type { AsyncJsEstimatorController, JsEstimatorController, JsEstimatorControllerOptions } from './index.js';

export type MlJsModelName = 'RandomForestRegressor' | 'RandomForestClassifier' |
  'DecisionTreeRegressor' | 'DecisionTreeClassifier' | 'KNeighborsClassifier';
export type ScikitJsSyncModelName = 'DecisionTreeRegressor' | 'DecisionTreeClassifier';
export interface HostEstimator {
  get_params(): Record<string, unknown>;
  set_params(params: Record<string, unknown>): HostEstimator;
  clone(): HostEstimator;
  fit(X: number[][], y: number[]): HostEstimator | Promise<HostEstimator>;
  predict(X: number[][]): number[] | number[][] | Promise<number[] | number[][]>;
  /** RandomForestClassifier only: tree-vote shares in the order of the declared classes. */
  predict_proba?(X: number[][], classes: readonly number[]): number[][];
  toJSON(): unknown | Promise<unknown>;
}
export interface SyncHostEstimator {
  get_params(): Record<string, unknown>;
  set_params(params: Record<string, unknown>): SyncHostEstimator;
  clone(): SyncHostEstimator;
  fit(X: number[][], y: number[]): SyncHostEstimator;
  predict(X: number[][]): number[] | number[][];
  toJSON(): unknown;
}
export interface HostTransformer {
  get_params(): Record<string, unknown>;
  set_params(params: Record<string, unknown>): HostTransformer;
  clone(): HostTransformer;
  fit(X: number[][], y?: number[]): HostTransformer | Promise<HostTransformer>;
  transform(X: number[][]): number[][] | Promise<number[][]>;
  fit_transform(X: number[][], y?: number[]): number[][] | Promise<number[][]>;
  toJSON(): unknown | Promise<unknown>;
}
export interface SyncHostTransformer {
  get_params(): Record<string, unknown>;
  set_params(params: Record<string, unknown>): SyncHostTransformer;
  clone(): SyncHostTransformer;
  fit(X: number[][], y?: number[]): SyncHostTransformer;
  transform(X: number[][]): number[][];
  fit_transform(X: number[][], y?: number[]): number[][];
  toJSON(): unknown;
}
export function load_ml_js(): Promise<Record<string, unknown>>;
export function load_scikit_js(tensorflow?: unknown): Promise<Record<string, unknown>>;
export function create_ml_js_estimator(options: {
  ml: Record<string, unknown>;
  estimator_name: MlJsModelName;
  params?: Record<string, unknown>;
}): SyncHostEstimator & { load(payload: unknown): SyncHostEstimator };
export function create_ml_js_pca(options: {
  ml: Record<string, unknown>;
  params?: Record<string, unknown>;
}): SyncHostTransformer & {
  inverse_transform(X: number[][]): number[][];
  load(payload: unknown): SyncHostTransformer;
};
export function create_ml_js_controller(options:
  Omit<JsEstimatorControllerOptions, 'controller_id' | 'create_estimator' | 'restore_estimator'> & {
    ml: Record<string, unknown>;
    estimator_name: MlJsModelName;
    controller_id?: string;
  }): JsEstimatorController;
export function create_scikit_js_estimator(options: {
  scikit_js: Record<string, unknown>;
  estimator_name: string;
  params?: Record<string, unknown>;
}): HostEstimator & HostTransformer & { load(payload: unknown): Promise<HostEstimator & HostTransformer> };
export function create_scikit_js_controller(options:
  Omit<JsEstimatorControllerOptions, 'controller_id' | 'create_estimator' | 'restore_estimator'> & {
    scikit_js: Record<string, unknown>;
    estimator_name: ScikitJsSyncModelName;
    controller_id?: string;
  }): JsEstimatorController;
export function create_scikit_js_async_controller(options:
  Omit<JsEstimatorControllerOptions, 'controller_id' | 'create_estimator' | 'restore_estimator'> & {
    scikit_js: Record<string, unknown>;
    estimator_name: string;
    controller_id?: string;
  }): AsyncJsEstimatorController;
