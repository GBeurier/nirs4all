/** Native Methods role registration; all fitting and prediction stay in WASM. */
export interface EstimatorRoleMatrix { data: Float64Array; rows: number; cols: number; }
export interface EstimatorFeatureResolution {
  sample_ids: string[];
  matrix: EstimatorRoleMatrix;
  axis?: number[] | Float64Array;
}
export interface TrainingAugmentationReceipt {
  method_id: string;
  seed: number | null;
  node_id: string;
  phase: 'FIT_CV' | 'REFIT';
  fold_id: string | null;
  calibration_ids: string[];
  evaluation_ids: string[];
  spectra: number[][];
  targets: number[][];
  parent_ids: string[][];
  parent_weights: number[][];
}
export interface EstimatorControllerOptions {
  methods: object;
  dag_ml: object;
  coreNative: { n4m_host_controller_specs_json(manifest: string): string };
  digest: (bytes: Uint8Array) => string;
  target_names: string[];
  resolve_features: (request: { key: string; view: { sample_ids: string[]; source_ids: string[]; partition: string }; task: Record<string, unknown> }) => EstimatorFeatureResolution;
  resolve_targets: (request: { sample_ids: string[]; task: Record<string, unknown> }) => EstimatorFeatureResolution;
  on_training_augmentation?: (receipt: TrainingAugmentationReceipt) => void;
}
export declare class N4mWasmEstimatorControllers {
  static bindMethods(methods: object, native: object, options: object): (name:string, ...args:unknown[]) => unknown;
  constructor(options: EstimatorControllerOptions);
  readonly manifests: Record<string, unknown>[];
  readonly callback: (owner: string, task_json: string) => string;
  planned(node: Record<string, unknown>): Record<string, unknown>;
  close(): void;
}
