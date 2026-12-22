import assert from 'node:assert/strict';
import test from 'node:test';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { openExperiment } from '../src/result-view.js';

const fixture = process.env.NIRS4ALL_EXPERIMENT_FIXTURE;

async function inputs() {
  const index = new Uint8Array(await readFile(resolve(fixture, 'experiment.json')));
  const inventory = JSON.parse(new TextDecoder().decode(index));
  const names = ['result_view.json', ...Object.keys(inventory.results).map((name) => `results/${name}`)];
  if (inventory.model_archive) names.push('model.n4a');
  const members = Object.fromEntries(await Promise.all(names.map(async (name) => [name, new Uint8Array(await readFile(resolve(fixture, name)))])));
  return { index, members };
}

test('native experiment projection preserves candidate scopes and query isolation', { skip: !fixture }, async () => {
  const { index, members } = await inputs();
  assert.ok(JSON.parse(new TextDecoder().decode(index)).model_archive, 'Real model fixture required for prediction closure');
  const experiment = await openExperiment(index, members);
  const projection = JSON.parse(new TextDecoder().decode(members['result_view.json']));
  assert.equal(experiment.validationLevel, 'hashed_native_projection');
  assert.equal(experiment.modelPredictionClosure, true);
  assert.deepEqual(experiment.unattestedDisplayFields, ['dataset', 'task_type']);
  const first = experiment.predictions()[0];
  assert.deepEqual(first, projection.predictions[0]);
  first.sample_ids[0] = 'changed';
  first.y_pred[0] = 999;
  assert.deepEqual(experiment.predictions()[0], projection.predictions[0]);
  const comparisons = experiment.compare();
  assert.deepEqual(comparisons[0].metrics, projection.score_set.reports[0].metrics);
  comparisons[0].metrics.changed = 999;
  assert.equal(experiment.compare()[0].metrics.changed, undefined);
  assert.throws(() => experiment.predictions({ variantId: 'absent' }), /Unknown variant/);
  assert.throws(() => experiment.compare({ variantId: 'absent' }), /Unknown variant/);
});

async function rehash(index, members) {
  const inventory = JSON.parse(new TextDecoder().decode(index));
  const { createHash } = await import('node:crypto');
  const hash = value => createHash('sha256').update(value).digest('hex');
  for (const name of Object.keys(inventory.results)) inventory.results[name] = hash(members[`results/${name}`]);
  inventory.result_view_sha256 = hash(members['result_view.json']);
  return new TextEncoder().encode(JSON.stringify(inventory));
}

test('model-free linked JSON must agree on the target axis', async () => {
  const { createHash } = await import('node:crypto');
  const encode = value => new TextEncoder().encode(JSON.stringify(value));
  const hash = value => createHash('sha256').update(value).digest('hex');
  const key = {
    producer_node: 'model', producer_port: 'oof', partition: 'test',
    level: 'sample', fold_id: null, variant_id: 'winner',
  };
  const prediction = {
    target_names: ['y'], target_width: 1, sample_ids: ['probe'], sample_indices: [0],
    variant_id: 'winner', score_links: { test: { report: key, purpose: 'measurement' } },
  };
  async function read(report) {
    const score_set = { reports: [report] };
    const scoreBytes = encode(score_set);
    const manifest = {
      schema_version: 2, engine: 'dag-ml', run_id: 'run', selected_variant_id: 'winner',
      score_links: 'dag-ml.score-links.v1', score_set_hash: hash(scoreBytes),
    };
    const index = encode({
      schema: 'nirs4all.experiment.v1', run_id: 'run', winner_variant_id: 'winner', model_archive: null,
      results: { 'manifest.json': '', 'score_set.json': '', 'predictions.parquet': '' },
    });
    const members = {
      'results/manifest.json': encode(manifest),
      'results/score_set.json': scoreBytes,
      // Model-free openExperiment hashes this opaque byte member.
      'results/predictions.parquet': Uint8Array.of(1),
      'result_view.json': encode({ manifest, score_set, predictions: [prediction] }),
    };
    return openExperiment(await rehash(index, members), members);
  }
  const report = { ...key, target_names: ['y'], target_width: 1 };
  const view = await read(report);
  assert.equal(view.validationLevel, 'hashed_native_projection');
  assert.equal(view.modelPredictionClosure, false);
  assert.deepEqual(view.compare()[0].target_names, ['y']);
  await assert.rejects(read({ ...report, target_names: ['foreign-target'] }), /target axis differs/);
  await assert.rejects(read({ ...report, target_width: 2 }), /target axis differs/);
  await assert.rejects(read({ ...report, producer_port: 'another-port' }), /Unresolved projected score report/);
});

test('rehashed forged prediction projection cannot claim native model closure', { skip: !fixture }, async () => {
  for (const field of ['y_pred', 'y_true', 'sample_ids', 'sample_indices', 'target_names', 'refit_context']) {
    const { index, members } = await inputs();
    const view = JSON.parse(new TextDecoder().decode(members['result_view.json']));
    const row = view.predictions.find(row => row.y_true.length);
    if (field === 'y_pred' || field === 'y_true') row[field][0] += 1000;
    else if (field === 'sample_ids' || field === 'sample_indices') [row[field][0], row[field][1]] = [row[field][1], row[field][0]];
    else if (field === 'target_names') row[field][0] = 'forged-target';
    else row[field] = 'forged-context';
    members['result_view.json'] = new TextEncoder().encode(JSON.stringify(view));
    await assert.rejects(openExperiment(await rehash(index, members), members), /predictions differ/, field);
  }
});

test('winner must be native and model-free validation never claims model closure', { skip: !fixture }, async () => {
  const { index, members } = await inputs();
  const plain = JSON.parse(new TextDecoder().decode(index));
  plain.model_archive = null;
  const result = await openExperiment(new TextEncoder().encode(JSON.stringify(plain)), members);
  assert.equal(result.modelPredictionClosure, false);
  const manifest = JSON.parse(new TextDecoder().decode(members['results/manifest.json']));
  const view = JSON.parse(new TextDecoder().decode(members['result_view.json']));
  delete manifest.selected_variant_id;
  view.manifest = manifest;
  members['results/manifest.json'] = new TextEncoder().encode(JSON.stringify(manifest));
  members['result_view.json'] = new TextEncoder().encode(JSON.stringify(view));
  await assert.rejects(openExperiment(await rehash(index, members), members), /manifest selected_variant_id/);
});

test('exact member tampering is rejected before querying', { skip: !fixture }, async () => {
  const { index, members } = await inputs();
  members['results/predictions.parquet'][0] ^= 1;
  await assert.rejects(openExperiment(index, members), /hash mismatch/);
});
