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
