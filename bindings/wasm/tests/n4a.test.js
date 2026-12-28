import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';

import { inspect_n4a_bytes, predict_n4a_native, produce_n4a_native, retrain_n4a_native } from '../src/n4a.js';
import { requireMethodsArtifact } from './methods-artifact.js';

// Boundary checks run before any WASM module is loaded. Exchange behaviour is
// qualified by tests/n4a-exchange-driver.mjs under the Rust exchange gate.
const bytes = new Uint8Array([1]);
const recipe = { steps: [], candidates: [] };

test('n4a actions accept exact bytes only', async () => {
  await assert.rejects(inspect_n4a_bytes('archive'), /exact bytes/);
  await assert.rejects(produce_n4a_native('{}', { source_id: 'spectra', recipe }), /exact bytes/);
  await assert.rejects(produce_n4a_native({ dataset: {} }, { source_id: 'spectra', recipe }), /exact bytes/);
  await assert.rejects(retrain_n4a_native(bytes, '{}'), /exact bytes/);
  await assert.rejects(retrain_n4a_native('archive', bytes), /exact bytes/);
  await assert.rejects(predict_n4a_native(bytes, { entrypoint: 'predict-external', source_id: 'spectra', record: '{}' }), /exact bytes/);
});

test('n4a actions refuse missing identifiers and recipes explicitly', async () => {
  await assert.rejects(produce_n4a_native(bytes, { recipe }), /source_id/);
  await assert.rejects(produce_n4a_native(bytes, { source_id: 'spectra' }), /recipe/);
  await assert.rejects(predict_n4a_native(bytes, { source_id: 'spectra' }), /entrypoint/);
  await assert.rejects(predict_n4a_native(bytes, { entrypoint: 'predict' }), /source_id/);
  await assert.rejects(predict_n4a_native(bytes, null), /Options must be an object/);
});

test('train and retrain plans type whole doubles by their Methods declarations', async t => {
  const artifact = requireMethodsArtifact(t);
  if (!artifact) return;
  const methods = await import(artifact.indexUrl.href), dag_ml = await import('dag-ml-wasm');
  dag_ml.initSync({ module: fs.readFileSync(new URL(import.meta.resolve('dag-ml-wasm/dag_ml_wasm_bg.wasm'))) });
  const X = Array.from({ length: 12 }, (_, row) => Array.from({ length: 5 }, (_, col) => Math.sin((row + 1) * (col + 1) * 0.3)));
  const ids = X.map((_, row) => `s${row}`);
  const record = new TextEncoder().encode(JSON.stringify({ schema: 'nirs4all.dataset.v1', schema_version: 1, origin_ids: ids, fold_ids: ids.map(() => null),
    dataset: { schema: 'nirs4all.multimodal-dataset', schema_version: 1, name: 'typed', sample_ids: ids,
      sources: [{ name: 'spectra', sample_ids: ids, representation_id: 'tabular_numeric', axes: ['sample', 'feature'],
        feature_names: null, axis_units: {}, axis_coordinates: {}, array: { dtype: 'float64', shape: [12, 5], values: X } }],
      y: { dtype: 'float64', shape: [12], values: X.map(row => row[0] - 2 * row[3]) }, groups: null,
      partitions: { dtype: '<U5', shape: [12], values: ids.map(() => 'train') } } }));
  // Ridge declares `alpha` as a double. JSON.stringify writes 4.0 as `4`.
  const text = alpha => `{"steps":[{"method_id":"models.regularized.ridge","role":"regressor","params":{}}],"candidates":[{"alpha":0.25},{"alpha":${alpha}}]}`;
  const options = { dag_ml, methods, run_id: 'run:typed', container_id: 'container:typed' };
  const identity = archive => archive.view.training.outcome.training_request_fingerprint;
  const produced = [];
  for (const alpha of ['4', '4.0']) produced.push(await produce_n4a_native(record, { ...options, source_id: 'spectra', recipe: text(alpha) }));
  assert.ok(identity(produced[0]));
  assert.equal(identity(produced[0]), identity(produced[1]));
  const retrained = await retrain_n4a_native(produced[0].archive_bytes, record, options);
  assert.equal(identity(retrained), identity(produced[1]));
  assert.deepEqual(retrained.warnings, []);
  // A transfer fits the same model on the same rows: no folds, the same predictions.
  const query = JSON.parse(new TextDecoder().decode(record));
  query.dataset.partitions.values = ids.map(() => 'test');
  const predicted = async ({ archive_bytes }) => {
    const { replay } = await predict_n4a_native(archive_bytes, { dag_ml, methods, entrypoint: 'predict-external',
      source_id: 'spectra', partition: 'test', record: new TextEncoder().encode(JSON.stringify(query)) });
    const { sample_ids: rows, values } = replay.outputs[0].prediction ?? replay.outputs[0].predictions[0];
    return ids.map(id => values[rows.indexOf(id)][0]);
  };
  const first = await predicted(produced[0]);
  const distance = values => Math.max(...values.map((value, row) => Math.abs(value - first[row])));
  const transfer = { ...options, mode: 'transfer' };
  const kept = await retrain_n4a_native(produced[0].archive_bytes, record, transfer);
  assert.equal(kept.view.training.outcome, null);
  assert.ok(distance(await predicted(kept)) < 1e-9);
  const new_model = { method_id: 'models.regularized.ridge', role: 'regressor', params: { alpha: 50 } };
  assert.ok(distance(await predicted(await retrain_n4a_native(produced[0].archive_bytes, record, { ...transfer, new_model }))) > 1e-6);
  await assert.rejects(retrain_n4a_native(produced[0].archive_bytes, record, { ...options, new_model }), /new_model needs mode transfer/);
  // Rows of another partition are not fitted: the result says how many.
  const partial = JSON.parse(new TextDecoder().decode(record));
  partial.dataset.partitions = { dtype: '<U7', shape: [12], values: ids.map((_, i) => (i > 9 ? 'test' : i > 8 ? 'predict' : 'train')) };
  const { warnings } = await produce_n4a_native(new TextEncoder().encode(JSON.stringify(partial)), { ...options, source_id: 'spectra', recipe: text('4') });
  assert.deepEqual(warnings, ['not predicted during training: 1 rows of the `predict` partition',
    'not predicted during training: 2 rows of the `test` partition']);
});
