import assert from 'node:assert/strict';
import fs from 'node:fs';
import {pathToFileURL} from 'node:url';

const core = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE));
const methods = await import(pathToFileURL(process.env.NIRS4ALL_METHODS_JS));
const model = await core.loadCalibrated(fs.readFileSync('calibrated.n4a'));
const record = JSON.parse(fs.readFileSync('predict.json', 'utf8'));
const input = JSON.parse(fs.readFileSync('input.json', 'utf8'));
const prediction = await core.predictCalibrated(model, record, {methods});
const result = {prediction};
if (Object.hasOwn(input, 'y')) {
  const truth = {sample_ids: input.sample_ids, values: input.y.map(y => [y])};
  result.metrics = await core.conformalMetrics(model, prediction, truth);
  await assert.rejects(core.conformalMetrics(model, prediction, {
    ...truth, sample_ids: [...truth.sample_ids].reverse()
  }), /identities/);
  result.refused = 'identities';
}
fs.writeFileSync('js.json', JSON.stringify(result));
