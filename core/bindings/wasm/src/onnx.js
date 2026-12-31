import { load_archive_v2_native } from './archive-v2.js';

function snapshot(values, Type, name) {
  if (!(values instanceof Type) || !(values.buffer instanceof ArrayBuffer)) {
    throw new TypeError(`${name} must be a non-shared ${Type.name}.`);
  }
  return new Type(values);
}

export async function write(method, graph, { feature_names, target_names, input_representation, output_representation }) {
  const bytes = snapshot(graph, Uint8Array, 'ONNX graph');
  const axes = JSON.stringify({
    feature_names, target_names,
    input_representation, output_representation,
  });
  const native = await load_archive_v2_native();
  return native[method](bytes, axes);
}

export async function inspect(method, archive) {
  const bytes = snapshot(archive, Uint8Array, 'ONNX archive');
  const native = await load_archive_v2_native();
  return JSON.parse(native[method](bytes));
}

export async function predict(method, archive, { values, shape, feature_names, input_representation, sample_ids }, { ort } = {}) {
  const runtime = ort?.env?.versions?.web;
  if (typeof runtime !== 'string' || runtime.length === 0 ||
      typeof ort.InferenceSession?.create !== 'function' || typeof ort.Tensor !== 'function') {
    throw new TypeError('An explicit onnxruntime-web module is required.');
  }
  const bytes = snapshot(archive, Uint8Array, 'ONNX archive');
  const neural = method === 'prepare_onnx_neural';
  const Type = neural && values instanceof Float64Array ? Float64Array : Float32Array;
  const input = snapshot(values, Type, 'Prediction values');
  const request = JSON.stringify({
    feature_names, input_representation, sample_ids, shape,
  });
  const native = await load_archive_v2_native();
  const plan = native[method](bytes, request, input);
  try {
    const { input_name: inputName, output_name: outputName, input_dtype: dtype = 'float32' } = JSON.parse(plan.info());
    const model = plan.model();
    const session = await ort.InferenceSession.create(model, { executionProviders: ['wasm'] });
    try {
      for (const [ports, name, type] of [
        [session.inputMetadata, inputName, dtype], [session.outputMetadata, outputName, 'float32'],
      ]) {
        if (ports.length !== 1 || ports[0].name !== name || !ports[0].isTensor || ports[0].type !== type) {
          throw new Error('ONNX session names or types differ from the Core model plan.');
        }
      }
      // Preserve close raw values until a fitted double-precision scaler has centered them.
      const Storage = dtype === 'float64' ? Float64Array : Float32Array;
      const tensor = new ort.Tensor(dtype, input instanceof Storage ? input : new Storage(input), JSON.parse(request).shape);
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
