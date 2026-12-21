// Optional consumer check. Compile explicitly with onnxruntime-web installed.
import * as ort from 'onnxruntime-web';
import {
  inspectOnnxLinear, predictOnnxLinear, writeOnnxLinear,
  type OnnxLinearInspection, type OnnxLinearPrediction,
} from '../../src/index.js';

const axes = {
  featureNames: ['pressure'], targetNames: ['response'], inputRepresentation: 'raw', outputRepresentation: 'original',
} as const;
const archive = await writeOnnxLinear(new Uint8Array(), axes);
const facts: OnnxLinearInspection = await inspectOnnxLinear(archive);
const input = {
  values: new Float32Array([1]),
  shape: [1, 1] as const,
  featureNames: axes.featureNames,
  sampleIds: ['sample'],
  inputRepresentation: axes.inputRepresentation,
};
const result: OnnxLinearPrediction = await predictOnnxLinear(archive, input, { ort });
const provider: 'wasm' = result.runtime.provider;
const version: string = result.runtime.version;
const values: Float32Array = result.values;
const shape: readonly [number, number] = result.shape;
void [facts.graph_sha256, provider, version, values, shape];
// @ts-expect-error The inference runtime is required.
await predictOnnxLinear(archive, input);
// @ts-expect-error Float64 cannot cross the float32 boundary.
await predictOnnxLinear(archive, { ...input, values: new Float64Array([1]) }, { ort });
