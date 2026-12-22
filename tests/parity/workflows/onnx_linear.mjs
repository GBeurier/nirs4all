import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';

const core = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE));
const request = JSON.parse(await readFile('request.json', 'utf8'));
const archive = await readFile('python.n4a');
const graph = await readFile('graph.onnx');
const info = await core.inspectOnnxLinear(archive);
const nodeArchive = await core.writeOnnxLinear(graph, {
  featureNames: request.feature_names,
  targetNames: request.target_names,
  inputRepresentation: request.input_representation,
  outputRepresentation: request.output_representation,
});
await writeFile('node.n4a', nodeArchive);

const ort = await import(pathToFileURL(process.env.NIRS4ALL_ORT_JS));
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
const input = {
  values: Float32Array.from(request.values.flat()),
  shape: [request.values.length, request.feature_names.length],
  featureNames: request.feature_names,
  sampleIds: request.sample_ids,
  inputRepresentation: request.input_representation,
};
const prediction = await core.predictOnnxLinear(archive, input, { ort });
assert(prediction.values instanceof Float32Array);
assert.equal(prediction.runtime.version, ort.env.versions.web);
await assert.rejects(
  () => core.predictOnnxLinear(archive, { ...input, featureNames: [...input.featureNames].reverse() }, { ort }),
  /invalid_feature_order/,
);
let representationRefusal;
if (info.scaled) {
  await assert.rejects(
    () => core.predictOnnxLinear(archive, { ...input, inputRepresentation: 'already_scaled' }, { ort }),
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
