import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const modules = resolve(process.env.NODE_CLIENT, 'node_modules');
const core = await import(pathToFileURL(resolve(modules, 'nirs4all/src/index.js')));
const request = JSON.parse(await readFile('request.json', 'utf8'));
const archive = await readFile('python.n4a');
const graph = await readFile('graph.onnx');
const info = await core.inspect_onnx_linear(archive);
const nodeArchive = await core.write_onnx_linear(graph, {
  feature_names: request.feature_names,
  target_names: request.target_names,
  input_representation: request.input_representation,
  output_representation: request.output_representation,
});
await writeFile('node.n4a', nodeArchive);

const ort = await import(pathToFileURL(resolve(modules, 'onnxruntime-web/dist/ort.node.min.mjs')));
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
const input = {
  values: Float32Array.from(request.values.flat()),
  shape: [request.values.length, request.feature_names.length],
  feature_names: request.feature_names,
  sample_ids: request.sample_ids,
  input_representation: request.input_representation,
};
const prediction = await core.predict_onnx_linear(archive, input, { ort });
assert(prediction.values instanceof Float32Array);
assert.equal(prediction.runtime.version, ort.env.versions.web);
await assert.rejects(
  () => core.predict_onnx_linear(archive, { ...input, feature_names: [...input.feature_names].reverse() }, { ort }),
  /invalid_feature_order/,
);
let representationRefusal;
if (info.scaled) {
  await assert.rejects(
    () => core.predict_onnx_linear(archive, { ...input, input_representation: 'already_scaled' }, { ort }),
    /input_representation_mismatch/,
  );
  representationRefusal = 'input_representation_mismatch';
}
await writeFile('node.json', JSON.stringify({
  info,
  prediction: { ...prediction, values: Array.from(prediction.values) },
  refused: 'invalid_feature_order',
  representation_refusal: representationRefusal,
}));
