import assert from 'node:assert/strict';
import test from 'node:test';
import { calibrate, robustness } from '../src/audit.js';

const skip = !process.env.NIRS4ALL_CORE_CLI && 'needs the program of Core';
const X = Array.from({ length: 10 }, (_, i) => [i, i + 1]);
const sample_ids = X.map(([i]) => 'row' + i), groups = X.map(([i]) => 'g' + Math.floor(i / 2));
const rows = { X, y: X, sample_ids, groups, metadata: { leaf: groups }, repetition: 'leaf', partition: { train: [0, 1], test: [2,3,4,5,6,7,8,9] } };

test('a fitted predictor sees only the chosen scans, with names and groups', { skip }, async () => {
  const model = { predict(x, info) {
    assert.equal(x.length, 8);
    assert.deepEqual(info.sample_ids, sample_ids.slice(2));
    assert.deepEqual(info.groups, groups.slice(2));
    assert.deepEqual(info.metadata.leaf, groups.slice(2));
    return x;
  } };
  const how = { selector: { partition: 'test', leaf: groups.slice(2) }, training_ids: ['row2'] };
  const made = await calibrate(model, rows, { ...how, coverages: 0.6 });
  assert.equal(made.guarantee, 'invalidated');
  assert.equal(made.calibrators.length, 2);
  assert.equal(made.calibrators[0]['[]'].scores.length, 4);
  const report = await robustness(model, rows, [{ kind: 'spectral_offset', severity: 1 }], how);
  assert.equal(report.reference.trained_samples, 1);
  assert.equal(report.scenarios[0].metrics[1].metrics.rmse, 1);
});

test('a function returns class probabilities for numbered rows', { skip }, async () => {
  const predict = (x, info) => {
    assert.equal(info.numbered_rows, true);
    return { classes: ['a', 'b'], values: x.map(([i]) => i % 2 ? [0.1, 0.9] : [0.8, 0.2]) };
  };
  const data = { X, y: X.map(([i]) => i % 2 ? 'b' : 'a') };
  const made = await calibrate(predict, data, { training_ids: ['s0'] });
  assert.deepEqual(made.options.classes, ['a', 'b']);
  assert.equal(made.guarantee, 'active');
  assert.equal((await robustness(predict, data, [])).reference.metrics[0].metrics.accuracy, 1);
});

test('a function recalibrates on the changed rows of a separate partition', { skip }, async () => {
  const data = (name) => ({ X, y: X.map(([i]) => i + 0.25), sample_ids: X.map(([i]) => name + i),
    partition: { train: [0, 1], test: [2,3,4,5,6,7,8,9] } });
  const result = await robustness(x => Float64Array.from(x, ([i]) => i), data('new'), [{ kind: 'spectral_offset', severity: 1 }],
    { mode: 'matched_recalibration', training_ids: ['held0'], calibration: { data: data('held'), selector: { partition: 'test' }, coverages: 0.8 } });
  assert.equal(result.reference.conformal.results[0].row_metrics.mean_width, 0.5);
  assert.equal(result.scenarios[0].conformal.results[0].row_metrics.mean_width, 1.5);
  assert.equal(result.scenarios[0].conformal.guarantee, 'active');
});

test('Core checks the scenarios before prediction and the names of the returned rows', { skip }, async () => {
  const change = { kind: 'spectral_offset', severity: 1 };
  let calls = 0;
  await assert.rejects(robustness(x => { calls++; return x; }, rows, [change, change]), /two scenarios/);
  assert.equal(calls, 0);
  const reversed = x => ({ sample_ids: [...sample_ids].reverse(), values: x });
  await assert.rejects(calibrate(reversed, rows), /another order/);
});
