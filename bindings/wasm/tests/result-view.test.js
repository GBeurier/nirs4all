import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { openExperiment, trainingResultView } from '../src/result-view.js';
import { RESULTS, digest, nativeResults, rewriteParquet } from './native-results.mjs';

const fixture = process.env.NIRS4ALL_EXPERIMENT_FIXTURE;

test('dense training views distinguish measured zero from masked storage', () => {
  const ids = ['one', 'two'];
  const truth = { values: [[0], [3]], validity_masks: [[true], [true]] };
  const outcome = {
    run_id: 'run', selected_variant_id: 'winner', score_set: { reports: [] },
    effective_plan: { id: 'plan', fold_set: { sample_ids: ids }, campaign: { metadata: { input_sample_ids: ids } } },
    oof_averages: [{
      predictions: { sample_ids: ids, values: [[1], [2]], target_names: ['y'], partition: 'validation', producer_node: 'model' },
      y_true: truth,
    }],
  };
  assert.deepEqual(trainingResultView(outcome).predictions()[0].y_true, [0, 3]);
  truth.validity_masks[0][0] = false;
  assert.throws(() => trainingResultView(outcome), /cannot represent masked targets/);
});

const sorted = value => (Array.isArray(value) ? value.map(sorted) : value && typeof value === 'object'
  ? Object.fromEntries(Object.keys(value).sort().map(key => [key, sorted(value[key])])) : value);

async function inputs() {
  const index = new Uint8Array(await readFile(resolve(fixture, 'experiment.json')));
  const inventory = JSON.parse(new TextDecoder().decode(index));
  const names = Object.keys(inventory.results).map((name) => `results/${name}`);
  if (inventory.model_archive) names.push('model.n4a');
  const members = Object.fromEntries(await Promise.all(names.map(async (name) => [name, new Uint8Array(await readFile(resolve(fixture, name)))])));
  return { index, members };
}

test('native experiment projection preserves candidate scopes and query isolation', { skip: !fixture }, async () => {
  const { index, members } = await inputs();
  assert.ok(JSON.parse(new TextDecoder().decode(index)).model_archive, 'Real model fixture required for prediction closure');
  const experiment = await openExperiment(index, members);
  const projection = await nativeResults(members);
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

function rehash(index, members) {
  const inventory = JSON.parse(new TextDecoder().decode(index));
  for (const name of Object.keys(inventory.results)) inventory.results[name] = digest(members[`results/${name}`]);
  return new TextEncoder().encode(JSON.stringify(inventory));
}

// A cross-validated Ridge run of the Python SDK, without its fitted state.
test('model-free linked results must agree on the target axis', async () => {
  const real = Object.fromEntries(RESULTS.map(name =>
    [name, new Uint8Array(readFileSync(new URL(`fixtures/linked_${name}`, import.meta.url)))]));
  const encode = value => new TextEncoder().encode(JSON.stringify(value));
  const manifest = JSON.parse(new TextDecoder().decode(real['results/manifest.json']));
  const open = members => openExperiment(rehash(encode({
    schema: 'nirs4all.experiment.v2', run_id: manifest.run_id, winner_variant_id: manifest.selected_variant_id,
    results: Object.fromEntries(RESULTS.map(name => [name.slice('results/'.length), ''])), model_archive: null,
  }), members), members);
  function read(change) {
    const scores = JSON.parse(new TextDecoder().decode(real['results/score_set.json']));
    Object.assign(scores.reports.find(report => report.partition === 'test' && report.fold_id === null), change);
    const members = { ...real, 'results/score_set.json': encode(sorted(scores)) };
    members['results/manifest.json'] = encode({ ...manifest, score_set_hash: digest(members['results/score_set.json']) });
    return open(members);
  }
  const view = await open({ ...real });
  assert.equal(view.validationLevel, 'hashed_native_projection');
  assert.equal(view.modelPredictionClosure, false);
  assert.deepEqual(view.compare()[0].target_names, ['y']);
  await read({});
  await assert.rejects(read({ target_names: ['foreign-target'] }), /score link disagrees with producer, variant, level or target axis/);
  await assert.rejects(read({ target_width: 2 }), /report has 1 target names for width 2/);
  await assert.rejects(read({ producer_port: 'another-port' }), /unresolved score link/);
});

test('rehashed forged prediction projection cannot claim native model closure', { skip: !fixture }, async () => {
  for (const field of ['y_pred', 'y_true', 'sample_ids', 'sample_indices', 'target_names', 'refit_context']) {
    const { index, members } = await inputs();
    // The first row holds the first values of each column.
    const [row] = (await nativeResults(members)).predictions, [first, second] = row[field];
    const [from, to] = {
      y_pred: () => [[first], [first + 1000]], y_true: () => [[first], [first + 1000]],
      sample_ids: () => [[first, second], [second, first]],
      sample_indices: () => [[BigInt(first), BigInt(second)], [BigInt(second), BigInt(first)]],
      target_names: () => [[JSON.stringify(row[field])], [JSON.stringify(row[field]).replace(/\w/u, '#')]],
      refit_context: () => [[row[field]], [row[field].replace(/\w/gu, 'x')]],
    }[field]();
    members['results/predictions.parquet'] = rewriteParquet(members['results/predictions.parquet'], from, to);
    await assert.rejects(openExperiment(rehash(index, members), members), /predictions differ/, field);
  }
});

test('winner must be native and model-free validation never claims model closure', { skip: !fixture }, async () => {
  const { index, members } = await inputs();
  const plain = JSON.parse(new TextDecoder().decode(index));
  plain.model_archive = null;
  const result = await openExperiment(new TextEncoder().encode(JSON.stringify(plain)), members);
  assert.equal(result.modelPredictionClosure, false);
  const manifest = JSON.parse(new TextDecoder().decode(members['results/manifest.json']));
  delete manifest.selected_variant_id;
  members['results/manifest.json'] = new TextEncoder().encode(JSON.stringify(manifest));
  await assert.rejects(openExperiment(rehash(index, members), members), /manifest selected_variant_id/);
});

test('exact member tampering is rejected before querying', { skip: !fixture }, async () => {
  const { index, members } = await inputs();
  members['results/predictions.parquet'][0] ^= 1;
  await assert.rejects(openExperiment(index, members), /hash mismatch/);
});

test('training projection uses signed original order and refuses caller permutations', { skip: !fixture }, async () => {
  const { execFileSync } = await import('node:child_process');
  const { mkdtemp, rm } = await import('node:fs/promises');
  const { tmpdir } = await import('node:os');
  assert.ok(process.env.NIRS4ALL_CORE_CLI && process.env.NIRS4ALL_MODEL_FIXTURE);
  const directory = await mkdtemp(resolve(tmpdir(), 'nirs4all-signed-result-order-'));
  try {
    const output = resolve(directory, 'loaded.json');
    execFileSync(process.env.NIRS4ALL_CORE_CLI, ['workflow-load', '--archive', process.env.NIRS4ALL_MODEL_FIXTURE, '--output', output]);
    const outcome = JSON.parse(await readFile(output, 'utf8')).training_outcome;
    const signed = outcome.effective_plan.campaign.metadata.input_sample_ids;
    assert.notDeepEqual(signed, [...signed].sort(), 'Fixture must exercise s1/s10 public-order hazard');
    const view = trainingResultView(outcome);
    for (const row of view.predictions()) {
      assert.deepEqual(row.sample_indices, row.sample_ids.map(id => signed.indexOf(id)));
    }
    assert.deepEqual(trainingResultView(outcome, signed).predictions(), view.predictions());
    assert.throws(() => trainingResultView(outcome, [...signed].reverse()), /signed input sample order/);
    const missing = structuredClone(outcome);
    delete missing.effective_plan.campaign.metadata.input_sample_ids;
    assert.throws(() => trainingResultView(missing), /Signed input sample identities/);
    assert.throws(() => trainingResultView(missing, signed), /Signed input sample identities/);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
