import assert from 'node:assert/strict';
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

const core = await import(pathToFileURL(process.env.NIRS4ALL_RAGGED_NODE).href), read = (name) => JSON.parse(fs.readFileSync(name, 'utf8'));
const save = (value) => fs.writeFileSync('js.json', JSON.stringify(value));
if (process.argv[2] === 'rank') {
  const calibrate = (coverages, archive) => core.command('conformal-calibrate', { input: 'calibration.json', archive: 'model.n4a', destination: archive,
    methodsLibrary: process.env.N4M_LIBRARY_PATH, sourceId: 'spectra', runId: 'conformal:rank', smallSamplePolicy: '"error"', coverages: JSON.stringify(coverages) });
  const { calibration } = await calibrate([0.92], 'js-finite.n4a');
  let refusal;
  await assert.rejects(calibrate([0.93], 'js-refused.n4a'), (error) => { refusal = error.message; return /finite-sample rank 13 exceeds calibration size 12/.test(refusal); });
  assert.ok(fs.existsSync('js-finite.n4a') && !fs.existsSync('js-refused.n4a'));
  save({ calibration, refusal });
  process.exit(0);
}
const input = read('input.json');
const prediction = await core.command('conformal-predict', { archive: 'calibrated.n4a', methodsLibrary: process.env.N4M_LIBRARY_PATH, runId: 'conformal:js' },
  { x: input.x, sample_ids: input.sample_ids });
const result = { prediction };
if (Object.hasOwn(input, 'y')) {
  const { calibration } = await core.command('conformal-load', { archive: 'calibrated.n4a' });
  const measure = (sample_ids) => core.command('conformal-metrics', {}, { calibration, intervals: prediction.interval_block, truth: { sample_ids, values: input.y.map((y) => [y]) } });
  result.metrics = await measure(input.sample_ids);
  await assert.rejects(measure([...input.sample_ids].reverse()), /identities/);
  result.refused = 'identities';
}
save(result);
