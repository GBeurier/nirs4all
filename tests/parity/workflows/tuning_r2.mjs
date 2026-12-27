import assert from 'node:assert/strict';
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

const { command, nativeJSON } = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE).href);
const methodsLibrary = process.env.N4M_LIBRARY_PATH, read = (name) => fs.readFileSync(name, 'utf8');
const tune = (data, archive) => command('tuning-run', { archive, methodsLibrary, runId: 'run:node:tune', trials: 4, seed: 91, metric: 'r2', sourceId: 'spectra', sampler: 'random' }, read(data));
const outcome = await tune('dataset.json', 'node.n4a');
const replay = await command('workflow-predict', { archive: 'node.n4a', methodsLibrary, runId: 'run:node:tune:predict' }, read('predict.json'));
await assert.rejects(tune('heldout.json', 'node-refused.n4a'), /only train partition/);
assert.ok(!fs.existsSync('node-refused.n4a'));
fs.writeFileSync('js.json', `{"outcome":${nativeJSON(outcome)},"replay":${nativeJSON(replay)},"refused":"only train partition"}`);
