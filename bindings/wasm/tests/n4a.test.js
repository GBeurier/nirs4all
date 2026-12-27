import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';

import { inspectN4aBytes, openN4aContainer, predictN4aNative, produceN4aNative, retrainN4aNative } from '../src/n4a.js';
import { requireMethodsArtifact } from './methods-artifact.js';

// Boundary checks run before any WASM module is loaded. Exchange behaviour is
// qualified by tests/n4a-exchange-driver.mjs under the Rust exchange gate.
const bytes = new Uint8Array([1]);
const recipe = { steps: [], candidates: [] };

test('n4a actions accept exact bytes only', async () => {
  await assert.rejects(inspectN4aBytes('archive'), /exact bytes/);
  await assert.rejects(produceN4aNative('{}', { sourceId: 'spectra', recipe }), /exact bytes/);
  await assert.rejects(produceN4aNative({ dataset: {} }, { sourceId: 'spectra', recipe }), /exact bytes/);
  await assert.rejects(retrainN4aNative(bytes, '{}'), /exact bytes/);
  await assert.rejects(retrainN4aNative('archive', bytes), /exact bytes/);
  await assert.rejects(predictN4aNative(bytes, { entrypoint: 'predict-external', sourceId: 'spectra', record: '{}' }), /exact bytes/);
});

test('n4a actions refuse missing identifiers and recipes explicitly', async () => {
  await assert.rejects(produceN4aNative(bytes, { recipe }), /sourceId/);
  await assert.rejects(produceN4aNative(bytes, { sourceId: 'spectra' }), /recipe/);
  await assert.rejects(predictN4aNative(bytes, { sourceId: 'spectra' }), /entrypoint/);
  await assert.rejects(predictN4aNative(bytes, { entrypoint: 'predict' }), /sourceId/);
  await assert.rejects(predictN4aNative(bytes, null), /Options must be an object/);
});

test('train and retrain plans type whole doubles by their Methods declarations', async t => {
  const artifact = requireMethodsArtifact(t);
  if (!artifact) return;
  const methods = await import(artifact.indexUrl.href), dagMl = await import('dag-ml-wasm');
  dagMl.initSync({ module: fs.readFileSync(new URL(import.meta.resolve('dag-ml-wasm/dag_ml_wasm_bg.wasm'))) });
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
  const options = { dagMl, methods, runId: 'run:typed', containerId: 'container:typed' };
  const identity = archive => archive.view.training.outcome.training_request_fingerprint;
  const produced = [];
  for (const alpha of ['4', '4.0']) produced.push(await produceN4aNative(record, { ...options, sourceId: 'spectra', recipe: text(alpha) }));
  assert.ok(identity(produced[0]));
  assert.equal(identity(produced[0]), identity(produced[1]));
  const retrained = await retrainN4aNative(produced[0].archiveBytes, record, options);
  assert.equal(identity(retrained), identity(produced[1]));
  assert.deepEqual(retrained.warnings, []);
  // A transfer fits the same model on the same rows: no folds, the same predictions.
  const query = JSON.parse(new TextDecoder().decode(record));
  query.dataset.partitions.values = ids.map(() => 'test');
  const predicted = async ({ archiveBytes }) => {
    const { replay } = await predictN4aNative(archiveBytes, { dagMl, methods, entrypoint: 'predict-external',
      sourceId: 'spectra', partition: 'test', record: new TextEncoder().encode(JSON.stringify(query)) });
    const { sample_ids: rows, values } = replay.outputs[0].prediction ?? replay.outputs[0].predictions[0];
    return ids.map(id => values[rows.indexOf(id)][0]);
  };
  const first = await predicted(produced[0]);
  const distance = values => Math.max(...values.map((value, row) => Math.abs(value - first[row])));
  const transfer = { ...options, mode: 'transfer' };
  const kept = await retrainN4aNative(produced[0].archiveBytes, record, transfer);
  assert.equal(kept.view.training.outcome, null);
  assert.ok(distance(await predicted(kept)) < 1e-9);
  const newModel = { method_id: 'models.regularized.ridge', role: 'regressor', params: { alpha: 50 } };
  assert.ok(distance(await predicted(await retrainN4aNative(produced[0].archiveBytes, record, { ...transfer, newModel }))) > 1e-6);
  await assert.rejects(retrainN4aNative(produced[0].archiveBytes, record, { ...options, newModel }), /new_model needs mode transfer/);
  // Rows of another partition are not fitted: the result says how many.
  const partial = JSON.parse(new TextDecoder().decode(record));
  partial.dataset.partitions = { dtype: '<U7', shape: [12], values: ids.map((_, i) => (i > 9 ? 'test' : i > 8 ? 'predict' : 'train')) };
  const { warnings } = await produceN4aNative(new TextEncoder().encode(JSON.stringify(partial)), { ...options, sourceId: 'spectra', recipe: text('4') });
  assert.deepEqual(warnings, ['not predicted during training: 1 rows of the `predict` partition',
    'not predicted during training: 2 rows of the `test` partition']);
});

test('archives of 1.10 retrain as 1.10', async t => {
  const artifact = requireMethodsArtifact(t);
  if (!artifact) return;
  const methods = await import(artifact.indexUrl.href), dagMl = await import('dag-ml-wasm');
  dagMl.initSync({ module: fs.readFileSync(new URL(import.meta.resolve('dag-ml-wasm/dag_ml_wasm_bg.wasm'))) });
  await methods.loadModule();
  // Written by the published release 1.10, with the numbers of its retrain.
  const folder = new URL('../../rust/nirs4all/tests/parity/fixtures/n4a_published_1_10/', import.meta.url);
  const expected = JSON.parse(fs.readFileSync(new URL('retrained.json', folder), 'utf8'));
  const rows = expected.predict.dataset.sources[0].array.values;
  const x = { data: Float64Array.from(rows.flat()), rows: rows.length, cols: rows[0].length };
  const check = async (label, archive, numbers) => {
    const container = await openN4aContainer(archive), { members } = container.view().readability.manifest;
    const model = methods.NativeEstimator.fromN4me(container.member(members.find(({ path }) => path.includes('/states/')).path));
    const { data } = model.decisionFunction ? model.decisionFunction(x) : model.predict(x);
    const difference = Math.max(...numbers.map((value, i) => Math.abs(value - data[i])));
    model.dispose();
    t.diagnostic(`${label}: retrain vs 1.10 ${difference}`);
    assert.ok(difference <= 1e-9, `${label}: ${difference}`);
  };
  const options = { dagMl, methods, runId: 'run:former', containerId: 'container:former' };
  for (const [name, task] of [['robust_pls', 'regression'], ['sparse_pls_da', 'classification'], ['lw_pls', 'regression']]) {
    const record = new TextEncoder().encode(JSON.stringify(expected.train[task]));
    const made = await retrainN4aNative(fs.readFileSync(new URL(`${name}.n4a`, folder)), record, options);
    await check(`${name}.n4a`, made.archiveBytes, expected.cases[name].retrained);
  }
});
