// Optional consumer check. Compile explicitly with onnxruntime-web installed.
import * as ort from 'onnxruntime-web';
import {
  inspect_onnx_linear, predict_onnx_linear, write_onnx_linear,
  type OnnxLinearInspection, type OnnxLinearPrediction,
} from '../../src/index.js';

const axes = {
  feature_names: ['pressure'], target_names: ['response'], input_representation: 'raw', output_representation: 'original',
} as const;
const archive = await write_onnx_linear(new Uint8Array(), axes);
const facts: OnnxLinearInspection = await inspect_onnx_linear(archive);
const input = {
  values: new Float32Array([1]),
  shape: [1, 1] as const,
  feature_names: axes.feature_names,
  sample_ids: ['sample'],
  input_representation: axes.input_representation,
};
const result: OnnxLinearPrediction = await predict_onnx_linear(archive, input, { ort });
const provider: 'wasm' = result.runtime.provider;
const version: string = result.runtime.version;
const values: Float32Array = result.values;
const shape: readonly [number, number] = result.shape;
void [facts.graph_sha256, provider, version, values, shape];
// @ts-expect-error The inference runtime is required.
await predict_onnx_linear(archive, input);
// @ts-expect-error Float64 cannot cross the float32 boundary.
await predict_onnx_linear(archive, { ...input, values: new Float64Array([1]) }, { ort });
