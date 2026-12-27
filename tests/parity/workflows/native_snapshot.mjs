// The run of a restored workspace in Node.js, and its experiment on a page.
import assert from 'node:assert/strict';
import { mkdtempSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import { pathToFileURL } from 'node:url';

const core = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE).href), read = (name) => JSON.parse(readFileSync(name, 'utf8'));
const request = read('request.json'), space = await core.openWorkspace('restored');
const [run] = await core.workspace(space, 'find_runs', { readOnly: true });
assert.equal(run.run_id, request.run_id);
const answer = await core.workspace(space, 'predict_matrix', { runId: request.run_id, x: request.x, sampleIds: request.sample_ids, readOnly: true });
writeFileSync('node-prediction.json', core.nativeJSON(answer));
if (process.argv[2] !== '--calibrated') {
  const folder = join(mkdtempSync('export-'), 'run');
  await core.workspace(space, 'export_run', { runId: request.run_id, destination: folder, readOnly: true });
  const files = Object.fromEntries(readdirSync(folder, { recursive: true, withFileTypes: true }).filter((item) => item.isFile())
    .map((item) => join(item.parentPath, item.name)).map((file) => [relative(folder, file), new Uint8Array(readFileSync(file))]));
  core.useWasm({ methods: await import(pathToFileURL(process.env.NIRS4ALL_METHODS_JS).href) });
  const experiment = await core.openExperiment(files);
  assert.deepEqual(experiment.predictions, read('rows.json'));
  files['results/score_set.json'][0] ^= 1;
  await assert.rejects(core.openExperiment(files));
}
