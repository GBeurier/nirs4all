import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { nativeWorkspace } from '../src/index.js';

test('native workspace reopens a standalone prediction and derives its intervals', {
  skip: !process.env.NIRS4ALL_CORE_CLI,
}, async t => {
  const fixture = new URL('../../../tests/parity/fixtures/standalone_prediction.json', import.meta.url);
  const { prediction_id, prediction, bounds, annotation, profile } = JSON.parse(await readFile(fixture, 'utf8'));
  const directory = await mkdtemp(join(tmpdir(), 'standalone prediction-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const workspace = join(directory, 'project');
  const created = await nativeWorkspace(workspace, { name: 'create', project_id: 'conformal' }, { readOnly: false });

  // Submit exact JSON text because JSON.stringify normally collapses signed zero.
  const operation = { name: 'append_prediction', prediction_id, prediction, bounds, annotation };
  const signedZero = '@fixture-negative-zero@';
  const submitted = JSON.stringify(operation, (_, value) => Object.is(value, -0) ? signedZero : value)
    .replaceAll(JSON.stringify(signedZero), '-0.0');
  const appended = await nativeWorkspace(workspace, submitted, { readOnly: false, expectedRevision: created.revision });
  const catalog = await nativeWorkspace(workspace, { name: 'list' });
  assert.equal(catalog.result.predictions.length, 1);
  const [summary] = catalog.result.predictions;
  assert.equal(summary.prediction_id, prediction_id);
  assert.equal(summary.profile, profile);
  const result = await nativeWorkspace(workspace, { name: 'read_prediction', prediction_id }, { expectedRevision: appended.revision });
  assert.equal(result.result.prediction.sample_labels[0], 'Thé vert n° 12');
  assert.equal(result.result.intervals[1].bounds, null);
  assert.deepEqual(result.result, {
    prediction_id,
    prediction,
    result_fingerprint: summary.result_fingerprint,
    intervals: bounds,
    annotation,
  });
});
