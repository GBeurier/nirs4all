import { load_archive_v2_native } from './archive-v2.js';

function snapshot(values, Type, name) {
  if (!(values instanceof Type) || !(values.buffer instanceof ArrayBuffer)) {
    throw new TypeError(`${name} must be a non-shared ${Type.name}.`);
  }
  return new Type(values);
}

export async function write_onnx_linear(graph, { feature_names, target_names, input_representation, output_representation }) {
  const bytes = snapshot(graph, Uint8Array, 'ONNX graph');
  const axes = JSON.stringify({
    feature_names, target_names,
    input_representation, output_representation,
  });
  const native = await load_archive_v2_native();
  return native.write_onnx_linear(bytes, axes);
}

export async function inspect_onnx_linear(archive) {
  const bytes = snapshot(archive, Uint8Array, 'ONNX archive');
  const native = await load_archive_v2_native();
  return JSON.parse(native.inspect_onnx_linear(bytes));
}

export async function predict_onnx_linear(archive, { values, shape, feature_names, input_representation, sample_ids }, { ort } = {}) {
  const runtime = ort?.env?.versions?.web;
  if (typeof runtime !== 'string' || runtime.length === 0 ||
      typeof ort.InferenceSession?.create !== 'function' || typeof ort.Tensor !== 'function') {
    throw new TypeError('An explicit onnxruntime-web module is required.');
  }
  const bytes = snapshot(archive, Uint8Array, 'ONNX archive');
  const input = snapshot(values, Float32Array, 'Prediction values');
  const request = JSON.stringify({
    feature_names, input_representation, sample_ids, shape,
  });
  const native = await load_archive_v2_native();
  const plan = native.prepare_onnx_linear(bytes, request, input);
  try {
    const { input_name: inputName, output_name: outputName } = JSON.parse(plan.info());
    const model = plan.model();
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
      const receipt = JSON.parse(plan.seal(returnedName, JSON.stringify(outputShape), result));
      return { values: result, ...receipt, runtime: { version: runtime, provider: 'wasm' } };
    } finally {
      await session.release();
    }
  } finally {
    plan.free();
  }
}
