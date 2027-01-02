import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import * as n4a from '../src/index.js';

const file = new URL('../../../conformance/functions/target_tables.json', import.meta.url);
const { X, sample_ids, targets, calibration, position, configuration } = JSON.parse(readFileSync(file));
const skip = !process.env.NIRS4ALL_CORE_CLI && 'needs NIRS4ALL_CORE_CLI';
const fit = truth => n4a.calibrate_predictions(truth, targets, sample_ids, { coverages: [calibration.coverage], training_ids: [] });

test('intervals follow the names in each table', { skip }, async () => {
  const { ash, oil } = calibration.new, names = Object.keys(calibration.truth);
  const given = await n4a.predictions(calibration.new, { sample_ids: ['e', 'f'] });
  const found = await n4a.predict_calibrated(await fit(calibration.truth), given), bands = [...await found.intervals];
  for (const [at, name] of names.entries()) assert.deepEqual(bands.filter(({ target }) => target === name).map(({ upper }) => upper), calibration.upper.map((row) => row[at]));
  const scores = await n4a.conformal_metrics(found, { ash, oil });
  assert.deepEqual(scores.map(score => score.unit_coverage), [1, 1]);
});

test('only one table has labels', { skip }, async () => {
  assert.deepEqual((await fit(position.values)).warnings, [position.warning]);
});

test('configuration with tables in memory', { skip }, async () => {
  const group = { site: configuration.site };
  const data = await n4a.dataset({ train_x: X, train_y: targets, train_group: group, test_x: X, test_y: configuration.test_y, test_m: group });
  assert.deepEqual((await n4a.y(data)).slice(4), position.values);
  assert.deepEqual((await n4a.metadata(data)).site, group.site.concat(group.site));
});
