// Verify compatibility with a consumer that supplies the optional ONNX runtime.
import * as ort from 'onnxruntime-web';
import {
  inspect_onnx_linear, predict_onnx_linear, write_onnx_linear,
  predict, inspect_onnx_neural, predict_onnx_neural, write_onnx_neural,
  type OnnxNeuralInspection, type OnnxNeuralPrediction,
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

const neuralArchive = await write_onnx_neural(new Uint8Array(), axes);
const neuralFacts: OnnxNeuralInspection = await inspect_onnx_neural(neuralArchive);
const neuralPrediction: OnnxNeuralPrediction = await predict_onnx_neural(neuralArchive, input, { ort });
void [neuralFacts.graph_sha256, neuralPrediction.runtime.provider];
// @ts-expect-error The inference runtime is required.
await predict_onnx_neural(neuralArchive, input);
const dtype: 'float32' | 'float64' = neuralFacts.input_dtype;
void dtype;
// @ts-expect-error Integer buffers cannot represent raw input spectra.
await predict_onnx_neural(neuralArchive, { ...input, values: new Int32Array([1]) }, { ort });
await predict_onnx_neural(neuralArchive, { ...input, values: new Float64Array([1]) }, { ort });

const rows = {
  profile: 'onnx-neural-regression@1', X: [[1]], sample_ids: ['s9'],
  feature_names: axes.feature_names, input_representation: axes.input_representation,
} as const;
const rowPrediction = await predict(neuralArchive, rows, { ort });
const matrix: number[][] = rowPrediction.y_pred;
void [matrix, rowPrediction.raw_values, rowPrediction.container_sha256];
// @ts-expect-error The neural profile requires an explicit runtime even through predict.
await predict(neuralArchive, rows);
