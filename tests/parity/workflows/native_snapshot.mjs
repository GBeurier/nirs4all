// The run of a restored workspace in Node.js, and its experiment on a page.
import assert from 'node:assert/strict';
import { mkdtempSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import { pathToFileURL } from 'node:url';

const core = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE).href), read = (name) => JSON.parse(readFileSync(name, 'utf8'));
const request = read('request.json'), space = await core.open_workspace('restored');
const [run] = await core.workspace(space, 'find_runs', { read_only: true });
assert.equal(run.run_id, request.run_id);
const answer = await core.workspace(space, 'predict_matrix', { run_id: request.run_id, x: request.x, sample_ids: request.sample_ids, read_only: true });
writeFileSync('node-prediction.json', core.native_json(answer));
const folder = join(mkdtempSync('export-'), 'run');
await core.workspace(space, 'export_run', { run_id: request.run_id, destination: folder, read_only: true });
const files = Object.fromEntries(readdirSync(folder, { recursive: true, withFileTypes: true }).filter((item) => item.isFile())
  .map((item) => join(item.parentPath, item.name)).map((file) => [relative(folder, file), new Uint8Array(readFileSync(file))]));
core.use_wasm({ methods: await import(pathToFileURL(process.env.NIRS4ALL_METHODS_JS).href) });
const experiment = await core.open_experiment(files);
assert.deepEqual(experiment.predictions, read('rows.json'));
files['results/score_set.json'][0] ^= 1;
await assert.rejects(core.open_experiment(files));
