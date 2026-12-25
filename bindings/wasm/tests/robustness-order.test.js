// The rows of the data and of the truth in the order of the user, as in Python, R and Octave.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { robustness, run } from '../src/index.js';

const methods = await import('@nirs4all/methods').then(async module => { await module.loadModule(); return module; }, () => null);
const read = async name => JSON.parse(await readFile(new URL(`../../../conformance/scenarios/data/${name}`, import.meta.url), 'utf8'));

test('robustness takes the truth in the order of the data', { skip: !methods && '@nirs4all/methods is not installed' }, async () => {
  const model = await run(await read('workflow_dense_12x7.json'), { methods, components: [1, 2], preprocessing: 'snv_savgol' });
  const cohort = await read('conformal_query_permuted.record.json'), { sample_ids: ids, y } = await read('conformal_query_permuted.json');
  assert.deepEqual(cohort.dataset.sample_ids, ids);
  assert.notDeepEqual(ids, [...ids].sort());
  const scenarios = [{ id: 'observed', kind: 'observed', severity: 0, seed: 0 }, { id: 'noise', kind: 'spectral_noise', severity: 0.05, seed: 3 }];
  const report = await robustness(model, cohort, { sample_ids: ids, values: y.map(value => [value]) }, { methods, scenarios });
  const truth = new Map(ids.map((id, i) => [id, y[i]]));
  for (const { sample_ids: rows, point_predictions: points, metrics } of report.scenarios) {
    assert.deepEqual([...rows].sort(), [...ids].sort());
    const errors = rows.map((id, i) => points[i][0] - truth.get(id));
    assert.ok(Math.abs(metrics.metrics.rmse - Math.sqrt(errors.reduce((sum, e) => sum + e * e, 0) / errors.length)) < 1e-12);
  }
});
