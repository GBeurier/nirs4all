import type { Workflow } from './workflow.js';
/** All blocks name their rows in `sample_ids`: align them with the query by ID. */
export interface CalibratedPrediction {
  schema: 'nirs4all.calibrated-prediction.v1';
  package_fingerprint: string;
  binding_id: string;
  dimensions: { sample_count: number; target_count: number };
  target_names: string[];
  sample_ids: string[];
  /** The values of `point_prediction`. */
  point_predictions?: number[];
  point_prediction: { sample_ids: string[]; values: number[][]; [field: string]: unknown };
  interval_block: Record<string, unknown>;
  guarantee: Record<string, unknown>;
  calibration_fingerprint: string;
  [field: string]: unknown;
}
export class CalibratedWorkflow {
  archive: Uint8Array;
  calibration: Record<string, unknown>;
  constructor(archive: Uint8Array, calibration: Record<string, unknown>);
  predict(value: unknown, options?: Record<string, unknown>): Promise<CalibratedPrediction>;
  export(): Uint8Array;
}
export function calibrate(model: Workflow | Uint8Array, value: unknown, options?: Record<string, unknown>): Promise<CalibratedWorkflow>;
/** Match the rows by `sample_ids`: a model trained in JavaScript returns them sorted by ID, a model of another host in your order. */
export function predictCalibrated(model: CalibratedWorkflow | Uint8Array, value: unknown, options?: Record<string, unknown>): Promise<CalibratedPrediction>;
export function conformalMetrics(model: CalibratedWorkflow, prediction: CalibratedPrediction, truth: { sample_ids: string[]; values: number[][] }): Promise<Record<string, unknown>>;
export function loadCalibrated(archive: Uint8Array, options?: Record<string, unknown>): Promise<CalibratedWorkflow>;
export function exportCalibrated(model: CalibratedWorkflow): Uint8Array;
/** One entry per row in every column. Repeated scans of one sample repeat its name in `sample_ids`. */
export interface ConformalRows {
  sample_ids: string[];
  /** One number per target, or one probability per class. */
  predictions: number[][];
  truth?: (number | string | boolean)[][];
  origin_ids?: string[];
  augmented?: boolean[];
  unit_ids?: string[];
  groups?: Record<string, (number | string | boolean)[]>;
}
export interface ConformalOptions {
  coverages: number[];
  multi_target_policy: 'marginal' | 'joint_max';
  small_sample_policy: 'error' | 'unbounded';
  /** Name of the independent unit that `unit_ids` holds. The sample by default. */
  unit?: string;
  group_by?: string[];
  classes?: (number | string | boolean)[];
  training_ids?: string[];
  training_unit_ids?: string[];
}
/** Node only: it starts the native Core program. With `model`, a `.n4a`, the calibration is written with it to `archive`. */
export function calibratePredictions(rows: ConformalRows, calibrationOptions: ConformalOptions, options?: { cli?: string; model?: string; archive?: string }): Promise<Record<string, unknown>>;
export function applyCalibration(calibration: Record<string, unknown> | string, rows: ConformalRows, options?: { cli?: string }): Promise<Record<string, unknown>>;
