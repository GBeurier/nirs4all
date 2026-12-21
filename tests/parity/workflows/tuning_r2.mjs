import assert from 'node:assert/strict';
import fs from 'node:fs';
import {pathToFileURL} from 'node:url';

const core = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE));
const read = name => JSON.parse(fs.readFileSync(name, 'utf8'));
const input = read('predict.json');
const options = {trials: 4, seed: 91, metric: 'r2', methodsLibrary: process.env.N4M_LIBRARY_PATH};
const model = await core.tune(read('dataset.json'), {...options, archive: 'node.n4a'});
const replay = await model.predict(input.x, {sampleIds: input.sample_ids});
await assert.rejects(
  core.tune(read('heldout.json'), {...options, archive: 'node-refused.n4a'}),
  /only train partition/,
);
assert.ok(!fs.existsSync('node-refused.n4a'));
fs.writeFileSync('js.json', JSON.stringify({outcome: model.outcome, replay, refused: 'only train partition'}));
