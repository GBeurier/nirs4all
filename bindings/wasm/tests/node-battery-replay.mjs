// A fresh process that predicts the held-out rows from saved files only (see node-battery.test.js).
import { existsSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { N4mRolePipeline, loadBrowserPipeline, predictN4aNative } from '../src/index.js';
import { batteryRuntime } from './node-battery-runtime.mjs';
import { byId } from './node-battery-cases.mjs';

const directory = process.argv[2], runtime = await batteryRuntime();
// Loading a saved model must never fit one.
for (const kind of ['RolePipeline', 'NativeEstimator']) {
  runtime.methods[kind].prototype.fit = () => { throw new Error('a replay must not fit'); };
}
const attempt = async (call) => { try { return { values: await call() }; } catch (error) { return { error: String(error?.message ?? error) }; } };

for (const name of readdirSync(directory).filter((file) => file.endsWith('.test.json'))) {
  const prefix = join(directory, name.slice(0, -'.test.json'.length)), query = readFileSync(join(directory, name), 'utf8');
  const answers = {};
  if (existsSync(`${prefix}.pipeline.json`)) {
    answers.pipeline = await attempt(async () => {
      const model = await loadBrowserPipeline(readFileSync(`${prefix}.pipeline.json`, 'utf8'));
      const [block] = (await model.predict(JSON.parse(query), runtime)).outputs[0].predictions;
      return byId(block.sample_ids, block.values);
    });
  }
  if (existsSync(`${prefix}.fitted.json`)) {
    answers.pipeline = await attempt(async () => {
      const model = await N4mRolePipeline.fromJSON(readFileSync(`${prefix}.fitted.json`, 'utf8'), runtime);
      const { sample_ids: ids, sources: [{ array }] } = JSON.parse(query).dataset;
      const { data, cols } = model.predict({ X: array.values, rows: ids.length, cols: array.shape[1] });
      return byId(ids, ids.map((_, i) => Array.from(data.slice(i * cols, (i + 1) * cols))));
    });
  }
  if (existsSync(`${prefix}.n4a`)) {
    answers.archive = await attempt(async () => {
      const { replay } = await predictN4aNative(new Uint8Array(readFileSync(`${prefix}.n4a`)),
        { ...runtime, record: new TextEncoder().encode(query), entrypoint: 'predict-external', sourceId: 'spectra' });
      const [output] = replay.outputs, block = output.prediction ?? output.predictions[0];
      return byId(block.sample_ids, block.values);
    });
  }
  writeFileSync(`${prefix}.replayed.json`, JSON.stringify(answers));
}
