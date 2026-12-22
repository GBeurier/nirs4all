import assert from 'node:assert/strict';
import fs from 'node:fs';
import {pathToFileURL} from 'node:url';

const core = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE));
const methods = await import(pathToFileURL(process.env.NIRS4ALL_METHODS_JS));
if (process.argv[2] === 'rank') {
  const archive = fs.readFileSync('model.n4a');
  const data = JSON.parse(fs.readFileSync('calibration.json', 'utf8'));
  const finite = await core.calibrate(archive, data, { methods, coverages: [0.92], smallSamplePolicy: 'error' });
  let refusal;
  await assert.rejects(
    () => core.calibrate(archive, data, { methods, coverages: [0.93], smallSamplePolicy: 'error' }),
    error => {
      refusal = error instanceof Error ? error.message : String(error);
      return /finite-sample rank 13 exceeds calibration size 12/.test(refusal);
    },
  );
  fs.writeFileSync('js-finite.n4a', core.exportCalibrated(finite));
  fs.writeFileSync('js.json', JSON.stringify({ calibration: finite.calibration, refusal }));
  process.exit(0);
}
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
