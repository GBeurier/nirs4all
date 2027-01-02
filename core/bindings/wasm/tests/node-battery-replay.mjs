// A fresh process that predicts the held-out rows from saved files only (see node-battery.test.js).
import { existsSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import * as n4a from '../src/index.js';
import { batteryRuntime } from './node-battery-runtime.mjs';
import { rowsById } from './node-battery-cases.mjs';

const directory = process.argv[2], { methods } = await batteryRuntime();
n4a.use_wasm({ methods });
// Loading a saved model must never fit one.
for (const kind of ['RolePipeline', 'NativeEstimator']) methods[kind].prototype.fit = () => { throw new Error('a replay must not fit'); };
const attempt = async (call) => { try { return { values: await call() }; } catch (error) { return { error: String(error?.message ?? error) }; } };
const predicted = async (model, query) => rowsById(await n4a.predict(model, query));

for (const name of readdirSync(directory).filter((file) => file.endsWith('.test.json'))) {
  const prefix = join(directory, name.slice(0, -'.test.json'.length)), query = readFileSync(join(directory, name), 'utf8'), answers = {};
  if (existsSync(`${prefix}.n4a`)) answers.archive = await attempt(async () => predicted(new Uint8Array(readFileSync(`${prefix}.n4a`)), query));
  writeFileSync(`${prefix}.replayed.json`, JSON.stringify(answers));
}
