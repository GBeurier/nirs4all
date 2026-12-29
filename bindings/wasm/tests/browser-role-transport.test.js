import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { bindOperations } from '../src/methods/browser-operations.mjs';
import { requireMethodsArtifact } from './methods-artifact.js';

const fixture = new URL('../../rust/nirs4all/tests/parity/fixtures/n4m_role_pipeline_methods.json', import.meta.url);
const data = JSON.parse(readFileSync(fixture, 'utf8'));
const matrix = (rows) => ({ rows: rows.length, cols: rows[0].length ?? 1, data: Float64Array.from(rows.flat()) });
const features = data.feature_names;
const classId = (name) => [2, 5, 8][data.classification.class_names.indexOf(name)];

for (const task of ['regression', 'classification']) {
  test(`browser role transport retains every ${task} step and checks imported state`, async (t) => {
    const artifact = requireMethodsArtifact(t);
    if (!artifact) return;
    const methods = await import(artifact.indexUrl.href);
    await methods.loadModule();
    const call = bindOperations(methods, {}, {});
    const expected = data[task];
    const steps = expected.steps.map((step) => ({ methodId: step.class.slice(4), params: step.params }));
    const manifest = JSON.parse(call('manifest'));
    for (const { methodId } of steps) {
      const owner = manifest.methods.find((item) => item.method_id === methodId);
      assert.deepEqual(JSON.parse(call('methodInfo', methodId)), owner);
    }
    assert.throws(() => call('methodInfo', 'unknown.role'), /Unknown Methods method/);
    const recipe = JSON.stringify(steps);
    const model = call('rolePipeline', recipe);
    t.after(() => call('dispose', model));
    const classifier = task === 'classification';
    const train = matrix(data.x_train), testRows = matrix(data.x_test);
    const target = classifier
      ? { labels: BigInt64Array.from(data.labels_train, (name) => BigInt(classId(name))) }
      : { y: matrix(data.y_train) };
    if (classifier) {
      const labels = target.labels.slice();
      labels[0] = 9007199254740993n;
      assert.throws(() => call('roleFit', model, train, { labels }, features), /safe integer/);
    }
    call('roleFit', model, train, target, features);
    const states = call('roleExport', model, false);
    // The sample filter in the four-step regression recipe has no state.
    assert.equal(states.length, expected.states.length);
    assert.ok(states.every((bytes) => bytes instanceof Uint8Array && bytes.length > 0));
    assert.throws(() => call('roleImport', recipe, states.slice(1), features), /state/i);
    const changed = structuredClone(steps);
    changed.find((step) => step.params.n_components).params.n_components = 1;
    assert.throws(() => call('roleImport', JSON.stringify(changed), states, features), /n_components/);
    changed.find((step) => step.params.n_components).params.n_components = -1;
    assert.throws(() => call('rolePipeline', JSON.stringify(changed)), /n_components|parameter/i);
    const restored = call('roleImport', recipe, states, features);
    t.after(() => call('dispose', restored));
    const operation = classifier ? 'roleLabels' : 'rolePredict';
    for (const pipeline of [model, restored]) {
      assert.throws(() => call(operation, pipeline, testRows, [...features].reverse()), /reordered/);
      const prediction = call(operation, pipeline, testRows, features);
      if (classifier) {
        assert.deepEqual(JSON.parse(call('classes', pipeline)), [2, 5, 8]);
        assert.deepEqual(JSON.parse(prediction), expected.predict.map(classId));
      } else {
        assert.equal(prediction.rows, testRows.rows);
        assert.equal(prediction.cols, 1);
        expected.predict.forEach((value, i) => assert.ok(Math.abs(prediction.data[i] - value) <= 1e-12));
      }
    }
  });
}

test('browser choices read only the requested fit entries', () => {
  const call = bindOperations({ manifest: () => ({ methods: [] }), getModule: () => ({}) }, {}, {});
  const model = { fitResult: () => ({
    scores: matrix([[1], [2]]),
    get coefficients() { assert.fail('unrequested entry'); },
  }) };
  assert.deepEqual(JSON.parse(call('fitEntries', model, ['scores'])), { scores: [[1], [2]] });
});

test('browser transport gives the middle of each learned interval', async (t) => {
  const artifact = requireMethodsArtifact(t);
  if (!artifact) return;
  const methods = await import(artifact.indexUrl.href);
  await methods.loadModule();
  const call = bindOperations(methods, {}, {});
  const params = { n_bins: 2, strategy: 'uniform', encode: 'ordinal', return_centers: true };
  const model = call('create', 'preprocessing.resampling.kbins_discretizer', JSON.stringify(params));
  t.after(() => call('dispose', model));
  call('fit', model, matrix([[0], [1], [3], [4]]), {});
  // Two intervals of the same width between 0 and 4: [0, 2] and [2, 4].
  assert.deepEqual([...call('entry', call('fitResult', model), 'bin_centers').data], [1, 3]);
});

test('the browser session of the transfer choice gives the ranking of the procedure of Methods', async (t) => {
  const artifact = requireMethodsArtifact(t);
  if (!artifact) return;
  const methods = await import(artifact.indexUrl.href);
  await methods.loadModule();
  const call = bindOperations(methods, {}, {});
  const first = matrix(data.x_train);
  const second = { ...first, data: first.data.map((value, at) => 1.3 * value + 0.2 + 0.01 * Math.sin(at)) };
  const context = call('transferContext');
  const settings = { ...JSON.parse(call('transferOptions', context)), n_components: 3, depth: 2 };
  assert.equal(settings.centroid_weight, 0.4);
  const steps = JSON.parse(call('transferCandidates', context)).map((text) => JSON.parse(text));
  const session = call('transferOpen', context, first, second, JSON.stringify(steps.map((_, at) => [at])), JSON.stringify(settings));
  t.after(() => call('transferClose', context, session));
  for (;;) {
    const [, chain] = JSON.parse(call('transferNext', context, session));
    if (chain.length === 0) break;
    let pair = [first, second];
    try {
      for (const { method_id, params } of chain.map((at) => steps[at])) {
        const step = call('create', method_id, JSON.stringify(params));
        call('fit', step, pair[0], {});
        pair = pair.map((rows) => call('transform', step, rows));
        call('dispose', step);
      }
    } catch {
      call('transferLeaveOut', context, session);
      continue;
    }
    call('transferSubmit', context, session, ...pair);
  }
  const found = call('transferResult', context, session);
  const { seed, ...params } = settings;
  const whole = call('procedure', 'utilities.transfer_choice', JSON.stringify(params), first, { XTarget: second });
  for (const name of ['scores', 'measures', 'chain_steps', 'chain_offsets']) {
    assert.deepEqual(call('entry', found, name), call('entry', whole, name), name);
  }
});
