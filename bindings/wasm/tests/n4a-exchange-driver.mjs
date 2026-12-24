// Node driver for the native <-> WASM `.n4a` exchange gate.
//
// Driven only by bindings/rust/nirs4all/tests/n4a_wasm_exchange.rs, which owns
// the fixtures, the native side and every assertion. Usage:
//   From the Core package root, run node /path/to/n4a-exchange-driver.mjs <job.json>
// The job names a command and file paths; results are written to `job.out`.
// A missing qualification input is a hard failure, never a skip.
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

import { exchange } from './n4a-exchange-cases.mjs';

const required = ['NIRS4ALL_METHODS_JS', 'NIRS4ALL_ESTIMATOR_ADAPTER_JS'];
const missing = required.filter((name) => !process.env[name]);
if (missing.length > 0) throw new Error(`Qualification environment incomplete: ${missing.join(', ')}`);

async function inNode(job) {
  const { loadArchiveV2Native } = await import(pathToFileURL('src/archive-v2.js'));
  const actions = await import(pathToFileURL('src/n4a.js'));
  const [methods, adapter] = await Promise.all(required.map((name) => import(pathToFileURL(process.env[name]))));
  await methods.loadModule();

  return exchange(job, {
    methods, adapter, actions, loadArchiveV2Native,
    read: path => new Uint8Array(fs.readFileSync(path)),
    writeArchive: bytes => fs.writeFileSync(job.archiveOut, bytes),
  });
}

const job = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const result = process.env.NIRS4ALL_CHROMIUM
  ? await (await import('./n4a-exchange-chromium.mjs')).inChromium(job)
  : await inNode(job);
fs.writeFileSync(job.out, JSON.stringify(result));
