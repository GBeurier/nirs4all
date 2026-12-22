import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { parse as parseYaml } from 'yaml';

import { loadPipelineDefinition, runBrowserPortablePipeline } from '../src/index.js';
import { requireMethodsArtifact } from './methods-artifact.js';

const read = path => readFileSync(new URL('../../../tests/parity/' + path, import.meta.url), 'utf8');
const oracle = JSON.parse(read('expected/portable_python_oracle.json'));

test('duplicate split keys are refused before loading a Methods runtime', async () => {
  for (const source of [
    '{"pipeline":[{"class":"n4m.KennardStone","params":{"test_size":0,"test_\\u0073ize":0.25}}]}',
    'pipeline:\n  - class: n4m.KennardStone\n    params: {test_size: 0, test_size: 0.25}',
  ]) {
    assert.throws(() => loadPipelineDefinition(source), /keys must be unique/);
    await assert.rejects(runBrowserPortablePipeline(source, oracle.dataset), /keys must be unique/);
  }
});

function close(actual, expected, tolerance) {
  assert.equal(actual.length, expected.length);
  actual.forEach((value, i) => assert.ok(Number.isFinite(value) && Math.abs(value - expected[i]) <= tolerance,
    `row ${i} expected ${expected[i]}, got ${value}`));
}

test('Core WASM executes the paired dense recipes against the full SDK oracle', async t => {
  const artifact = requireMethodsArtifact(t);
  if (!artifact) return;
  const methods = await import(artifact.indexUrl.href);
  const { dataset, cases, metadata: { tolerances } } = oracle;
  const ids = Array.from({ length: dataset.rows }, (_, i) => 'position_' + i);
  assert.ok(new Set(cases.map(item => item.name)).size >= 4);
  const orders = JSON.parse(read('expected/portable_split_order.json'));
  assert.equal(orders.length, 3);
  for (const expected of [...cases, ...orders]) {
    const run = extension => {
      const source = read('fixtures/' + expected.name + extension);
      if (!expected.prefix_length) return runBrowserPortablePipeline(source, dataset, { methods });
      const definition = parseYaml(source);
      const steps = definition.pipeline;
      steps.splice(expected.prefix_length, 0, steps.shift());
      return runBrowserPortablePipeline(definition, dataset, { methods });
    };
    const actual = await run('.json');
    assert.deepEqual(await run('.yaml'), actual);
    assert.equal(actual.profile, 'portable_linear_regression.v1');
    assert.equal(actual.owner_profile, 'pipeline_steps.v1');
    assert.equal(actual.name, expected.name);
    assert.deepEqual(actual.split, expected.split);
    assert.deepEqual(actual.identities.sample_ids, ids);
    assert.deepEqual(actual.identities.training_sample_ids, expected.split.trainIndices.map(i => ids[i]));
    assert.deepEqual(actual.identities.evaluation_sample_ids, expected.split.testIndices.map(i => ids[i]));
    close(actual.targets, expected.targets, tolerances.targets_abs);
    assert.equal(actual.variants.length, expected.variants.length);
    actual.variants.forEach((variant, i) => {
      const reference = expected.variants[i];
      assert.equal(variant.n_components, reference.n_components);
      close(variant.predictions, reference.predictions, tolerances.predictions_abs);
      close([variant.rmse], [reference.rmse], tolerances.rmse_abs);
    });
    assert.equal(actual.selected.n_components, expected.selected.n_components);
    assert.deepEqual(actual.selected, actual.variants.find(v => v.ordinal === actual.owner.decision.selected_candidate_id));
    assert.equal(actual.selected.rmse, actual.owner.decision.selected_score);
  }
  const fixture = JSON.parse(read('fixtures/portable_snv_pls.json'));
  await assert.rejects(runBrowserPortablePipeline(fixture, dataset, { methods, folds: 3 }), /Unsupported portable option/);
  fixture.pipeline[0].class = 'unknown.role';
  await assert.rejects(runBrowserPortablePipeline(fixture, dataset, { methods }), /unknown|unsupported|not admitted/i);
});

// 30 rows whose class shifts one band; Kennard-Stone holds 30 % out.
function classDataset() {
  const order = [2, 0, 1];
  const X = Array.from({ length: 30 }, (_, r) => Array.from({ length: 8 }, (_, c) =>
    1 + 0.05 * c + (c === order[r % 3] * 2 + 1 ? 0.6 : 0) + 0.01 * ((r * 7 + c * 3) % 11)));
  return { X, classes: X.map((_, r) => order[r % 3]), y: X.map((row, r) => 2 * row[1] - row[4] + 0.1 * (r % 5)),
    sample_ids: X.map((_, r) => 'row_' + (30 - r)) };
}

// Direct Methods calls: fit each branch on the training rows, join the columns
// in declaration order, then fit the terminal model on the same rows.
function direct(methods, methodIds, terminal, params, X, train, evaluation, target) {
  const matrix = rows => ({ data: Float64Array.from(rows.flat()), rows: rows.length, cols: rows[0].length });
  const split = ({ data, rows, cols }) => Array.from({ length: rows }, (_, i) => Array.from(data.subarray(i * cols, (i + 1) * cols)));
  const fitRows = train.map(i => X[i]), evalRows = evaluation.map(i => X[i]);
  const joined = [fitRows.map(() => []), evalRows.map(() => [])];
  for (const id of methodIds) {
    const step = new (methods.methodClass(id))({});
    try {
      step.fit(matrix(fitRows));
      [fitRows, evalRows].forEach((rows, k) => split(step.transform(matrix(rows))).forEach((row, i) => joined[k][i].push(...row)));
    } finally { step.dispose(); }
  }
  const model = new (methods.methodClass(terminal))(params);
  try {
    if (Number.isInteger(target[0])) {
      model.fit(matrix(joined[0]), undefined, { labels: BigInt64Array.from(train, i => BigInt(target[i])) });
      return Array.from(model.predictLabels(matrix(joined[1])), Number);
    }
    model.fit(matrix(joined[0]), matrix(train.map(i => [target[i]])));
    return Array.from(model.predict(matrix(joined[1])).data);
  } finally { model.dispose(); }
}

test('Core WASM evaluates branched and classification definitions like direct Methods calls', async t => {
  const artifact = requireMethodsArtifact(t);
  if (!artifact) return;
  const methods = await import(artifact.indexUrl.href);
  await methods.loadModule();
  const { X, y, classes, sample_ids } = classDataset();
  const branch = [{ branch: [{ name: 'z_msc', steps: [{ class: 'n4m.MSC' }] }, { name: 'a_snv', steps: [{ class: 'n4m.SNV' }] }] }, { merge: 'features' }];
  const split = { class: 'n4m.KennardStone', params: { test_size: 0.3 } };
  const pls = { model: { class: 'n4m.PLS', params: { n_components: 2 } } };
  const plsda = { model: { class: 'n4m.SparsePLSDA', params: { n_components: 2, sparsity_lambda: 0.05 } } };
  const both = ['preprocessing.scatter.msc', 'preprocessing.scatter.snv'], snv = ['preprocessing.scatter.snv'];
  for (const [profile, steps, methodIds] of [
    ['portable_feature_regression.v1', [...branch, pls], both],
    ['portable_feature_classification.v1', [...branch, plsda], both],
    ['portable_linear_classification.v1', [{ class: 'n4m.SNV' }, plsda], snv],
  ]) for (const holdout of [true, false]) {
    const classification = steps.at(-1) === plsda, target = classification ? classes : y;
    const result = await runBrowserPortablePipeline({ pipeline: holdout ? [split, ...steps] : steps },
      { X, y: target, sample_ids }, { methods });
    assert.equal(result.profile, profile);
    const { trainIndices: train, testIndices: evaluation } = result.split;
    assert.equal(evaluation.length, holdout ? 9 : 30);
    assert.deepEqual(result.identities.evaluation_sample_ids, evaluation.map(i => sample_ids[i]));
    assert.deepEqual(result.targets, evaluation.map(i => target[i]));
    const { model } = steps.at(-1);
    const expected = direct(methods, methodIds, classification ? 'models.sparse.sparse_pls_da' : 'models.pls.pls_regression',
      model.params, X, train, evaluation, target);
    if (classification) {
      assert.deepEqual(result.selected.predictions, expected);
      close([result.selected.accuracy], [expected.filter((v, i) => v === result.targets[i]).length / expected.length], 1e-15);
    } else {
      close(result.selected.predictions, expected, 1e-10);
      close([result.selected.rmse], [Math.sqrt(expected.reduce((sum, v, i) => sum + (v - result.targets[i]) ** 2, 0) / expected.length)], 1e-10);
    }
  }
});
