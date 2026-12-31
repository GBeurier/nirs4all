import type {
  OnnxLinearAxes, OnnxLinearInput, OnnxLinearInspection, OnnxLinearOrt, OnnxLinearPrediction,
} from './onnx-linear.js';

export type OnnxNeuralAxes = OnnxLinearAxes;
export interface OnnxNeuralInput extends Omit<OnnxLinearInput, 'values'> {
  values: Float32Array | Float64Array;
}
export interface OnnxNeuralInspection extends OnnxLinearInspection {
  profile: 'onnx-neural-regression@1';
  batch_symbol: string;
  input_dtype: 'float32' | 'float64';
}
export interface OnnxNeuralOrt extends OnnxLinearOrt {
  readonly Tensor: OnnxLinearOrt['Tensor'] & (new (
    type: 'float64', values: Float64Array, shape: readonly number[]
  ) => InstanceType<OnnxLinearOrt['Tensor']>);
}
export type OnnxNeuralPrediction = OnnxLinearPrediction;

/** Validate and write an ONNX-neural archive through Core. */
export function write_onnx_neural(graph: Uint8Array, axes: OnnxNeuralAxes): Promise<Uint8Array>;
/** Inspect the Core archive and graph without loading an execution runtime. */
export function inspect_onnx_neural(archive: Uint8Array): Promise<OnnxNeuralInspection>;
/** Predict with the caller-supplied local onnxruntime-web WASM runtime. */
export function predict_onnx_neural(archive: Uint8Array, input: OnnxNeuralInput, options: { ort: OnnxNeuralOrt }): Promise<OnnxNeuralPrediction>;
