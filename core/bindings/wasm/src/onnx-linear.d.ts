export interface OnnxLinearAxes {
  feature_names: readonly string[];
  target_names: readonly string[];
  input_representation: string;
  output_representation: string;
}

export interface OnnxLinearInspection {
  profile: string;
  input_name: string;
  output_name: string;
  feature_count: number;
  target_count: number;
  batch_symbol: string | null;
  scaled: boolean;
  input_representation: string;
  output_representation: string;
  feature_names: string[];
  target_names: string[];
  graph_sha256: string;
  container_sha256: string;
  model_fingerprint: string;
}

export interface OnnxLinearInput {
  values: Float32Array;
  shape: readonly [rows: number, features: number];
  feature_names: readonly string[];
  input_representation: string;
  sample_ids: readonly string[];
}

interface OrtTensor {
  readonly type: string;
  readonly data: unknown;
  readonly dims: readonly number[];
}

interface OrtPort {
  readonly name: string;
  readonly isTensor: boolean;
  readonly type?: string;
}

interface OrtSession {
  readonly inputMetadata: readonly OrtPort[];
  readonly outputMetadata: readonly OrtPort[];
  run(feeds: Record<string, OrtTensor>): Promise<Record<string, OrtTensor>>;
  release(): Promise<void>;
}

/** Structural type for the explicitly supplied onnxruntime-web module. */
export interface OnnxLinearOrt {
  readonly env: { readonly versions: { readonly web?: string } };
  readonly Tensor: new (type: 'float32', values: Float32Array, shape: readonly number[]) => OrtTensor;
  readonly InferenceSession: {
    create(model: Uint8Array, options: { executionProviders: ['wasm'] }): Promise<OrtSession>;
  };
}

export interface OnnxLinearPrediction {
  values: Float32Array;
  shape: readonly [rows: number, targets: number];
  sample_ids: string[];
  target_names: string[];
  output_representation: string;
  model_fingerprint: string;
  container_sha256: string;
  graph_sha256: string;
  /** Version reported by onnxruntime-web. */
  runtime: { version: string; provider: 'wasm' };
}

/** Validate and write an ONNX-linear archive through Core. */
export function write_onnx_linear(graph: Uint8Array, axes: OnnxLinearAxes): Promise<Uint8Array>;
/** Inspect the Core archive and graph without loading an execution runtime. */
export function inspect_onnx_linear(archive: Uint8Array): Promise<OnnxLinearInspection>;
/** Predict with the caller-supplied local onnxruntime-web WASM runtime. */
export function predict_onnx_linear(archive: Uint8Array, input: OnnxLinearInput, options: { ort: OnnxLinearOrt }): Promise<OnnxLinearPrediction>;
