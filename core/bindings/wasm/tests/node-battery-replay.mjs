// A fresh process that predicts the held-out rows from saved files only (see node-battery.test.js).
import { existsSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import * as n4a from '../src/index.js';
import { batteryRuntime } from './node-battery-runtime.mjs';
import { byId } from './node-battery-cases.mjs';

const directory = process.argv[2], runtime = await batteryRuntime(), { methods } = runtime;
n4a.use_wasm({ methods });
// Loading a saved model must never fit one.
for (const kind of ['RolePipeline', 'NativeEstimator']) methods[kind].prototype.fit = () => { throw new Error('a replay must not fit'); };
const attempt = async (call) => { try { return { values: await call() }; } catch (error) { return { error: String(error?.message ?? error) }; } };
const predicted = async (model, query) => {
  const [{ sample_ids: ids, values }] = (await n4a.predict(model, query)).outputs[0].predictions;
  return byId(ids, values);
};

for (const name of readdirSync(directory).filter((file) => file.endsWith('.test.json'))) {
  const prefix = join(directory, name.slice(0, -'.test.json'.length)), query = readFileSync(join(directory, name), 'utf8'), answers = {};
  if (existsSync(`${prefix}.pipeline.json`)) answers.pipeline = await attempt(async () => predicted(await n4a.load_model(readFileSync(`${prefix}.pipeline.json`, 'utf8')), query));
  if (existsSync(`${prefix}.n4a`)) answers.archive = await attempt(async () => {
    const { replay } = await n4a.predict_n4a_native(new Uint8Array(readFileSync(`${prefix}.n4a`)),
      { ...runtime, record: new TextEncoder().encode(query), entrypoint: 'predict-external', source_id: 'spectra' });
    const [output] = replay.outputs, { sample_ids: ids, values } = output.prediction ?? output.predictions[0];
    return byId(ids, values);
  });
  // A recipe without a model gives the state of its steps, which the page has no public function for.
  if (existsSync(`${prefix}.fitted.json`)) answers.pipeline = await attempt(() => {
    const { recipe, states } = JSON.parse(readFileSync(`${prefix}.fitted.json`, 'utf8')), { sample_ids: ids, sources: [{ array }] } = JSON.parse(query).dataset;
    const model = methods.RolePipeline.fromStates(recipe.pipeline, states.map(({ n4me_base64: text }) => Uint8Array.from(Buffer.from(text, 'base64'))));
    const { data, cols } = model.predict({ data: Float64Array.from(array.values.flat()), rows: ids.length, cols: array.shape[1] });
    return byId(ids, ids.map((_, i) => Array.from(data.slice(i * cols, (i + 1) * cols))));
  });
  writeFileSync(`${prefix}.replayed.json`, JSON.stringify(answers));
}
