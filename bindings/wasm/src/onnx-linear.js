import { loadArchiveV2Native } from './archive-v2.js';

function snapshot(values, Type, name) {
  if (!(values instanceof Type) || !(values.buffer instanceof ArrayBuffer)) {
    throw new TypeError(`${name} must be a non-shared ${Type.name}.`);
  }
  return new Type(values);
}

// wasm-bindgen throws bare strings for typed owner refusals.
function owner(call) {
  try {
    return call();
  } catch (error) {
    throw typeof error === 'string' ? new Error(error) : error;
  }
}

export async function writeOnnxLinear(graph, { featureNames, targetNames, inputRepresentation, outputRepresentation }) {
  const bytes = snapshot(graph, Uint8Array, 'ONNX graph');
  const axes = JSON.stringify({
    feature_names: featureNames, target_names: targetNames,
    input_representation: inputRepresentation, output_representation: outputRepresentation,
  });
  const native = await loadArchiveV2Native();
  return owner(() => native.write_onnx_linear(bytes, axes));
}

export async function inspectOnnxLinear(archive) {
  const bytes = snapshot(archive, Uint8Array, 'ONNX archive');
  const native = await loadArchiveV2Native();
  return JSON.parse(owner(() => native.inspect_onnx_linear(bytes)));
}

export async function predictOnnxLinear(archive, { values, shape, featureNames, inputRepresentation, sampleIds }, { ort } = {}) {
  const runtime = ort?.env?.versions?.web;
  if (typeof runtime !== 'string' || runtime.length === 0 ||
      typeof ort.InferenceSession?.create !== 'function' || typeof ort.Tensor !== 'function') {
    throw new TypeError('An explicit onnxruntime-web module is required.');
  }
  const bytes = snapshot(archive, Uint8Array, 'ONNX archive');
  const input = snapshot(values, Float32Array, 'Prediction values');
  const request = JSON.stringify({
    feature_names: featureNames, input_representation: inputRepresentation, sample_ids: sampleIds, shape,
  });
  const native = await loadArchiveV2Native();
  const plan = owner(() => native.prepare_onnx_linear(bytes, request, input));
  try {
    const { input_name: inputName, output_name: outputName } = JSON.parse(owner(() => plan.info()));
    const model = owner(() => plan.model());
    const session = await ort.InferenceSession.create(model, { executionProviders: ['wasm'] });
    try {
      for (const [ports, name] of [[session.inputMetadata, inputName], [session.outputMetadata, outputName]]) {
        if (ports.length !== 1 || ports[0].name !== name || !ports[0].isTensor || ports[0].type !== 'float32') {
          throw new Error('ONNX session names or types differ from the Core model plan.');
        }
      }
      const tensor = new ort.Tensor('float32', input, JSON.parse(request).shape);
      const outputs = await session.run({ [inputName]: tensor });
      const [returnedName] = Object.keys(outputs);
      const output = outputs[returnedName];
      if (output?.type !== 'float32') throw new TypeError('Expected an ONNX float32 output tensor.');
      const result = output.data;
      if (!(result instanceof Float32Array) || !(result.buffer instanceof ArrayBuffer)) {
        throw new TypeError('Expected a non-shared Float32Array from the ONNX session.');
      }
      const outputShape = output.dims;
      const receipt = JSON.parse(owner(() => plan.seal(returnedName, JSON.stringify(outputShape), result)));
      return { values: result, ...receipt, runtime: { version: runtime, provider: 'wasm' } };
    } finally {
      await session.release();
    }
  } finally {
    plan.free();
  }
}
