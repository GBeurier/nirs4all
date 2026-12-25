import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { NativeMultimodal, NativePipeline, runMultimodal, runPipeline } from 'nirs4all';

test('native pipeline refuses a contradictory stack request before dispatch', async () => {
  await assert.rejects(runPipeline(null, { stack: {}, steps: [], candidates: [] }), /exactly one/);
});

test('native training refuses an integer that JavaScript has rounded', async () => {
  const io = { dataset: (value) => ({ toJSON: () => value }) };
  const options = { io, methodsLibrary: 'unused', cli: '/nonexistent/core' };
  const recipe = (seed) => ({ steps: [{ method_id: 'models.pls.sparse_pls', params: { seed } }], candidates: [{}] });
  // The dataset holds real numbers of that size.
  const dataset = { y: [2 ** 60] };
  for (const [rounded, exact] of [[9007199254740995, 9007199254740995n], [2 ** 53, 2n ** 53n]]) {
    await assert.rejects(runPipeline(dataset, recipe(rounded), options), /Supply a BigInt/);
    await assert.rejects(runPipeline(dataset, recipe(exact), options), /ENOENT/);
    await assert.rejects(runMultimodal(dataset, recipe(rounded), [], options), /Supply a BigInt/);
    await assert.rejects(runMultimodal(dataset, recipe(exact), [], options), /ENOENT/);
  }
});

test('results with a seed above 2^53 are plain JSON and the exact text stays available', () => {
  const outcome = '{"seed":42776748374124289,"alpha":0.5}', config = '{"seed":42776748374124289}';
  const pipeline = new NativePipeline(`{"config":${config},"training_outcome":${outcome}}`);
  const multimodal = new NativeMultimodal(`{"config":${config},"target_models":[{"model":{"training_outcome":${outcome}}}]}`);
  assert.equal(JSON.stringify(pipeline.outcome), JSON.stringify(JSON.parse(outcome)));
  assert.equal(JSON.stringify(multimodal.outcomes), JSON.stringify([JSON.parse(outcome)]));
  for (const model of [pipeline, multimodal]) {
    assert.equal(JSON.stringify(model.config), JSON.stringify(JSON.parse(config)));
    assert.match(model.toNativeJSON(), /42776748374124289/);
  }
});

test('native prediction reads typed-array rows and refuses values JSON cannot carry', {
  skip: !process.env.NIRS4ALL_CORE_CLI || !process.env.N4M_LIBRARY_PATH,
}, async () => {
  const fixture = new URL('../../../tests/parity/fixtures/native_stack.json', import.meta.url);
  const { dataset, query } = JSON.parse(await readFile(fixture, 'utf8'));
  const model = await runPipeline(dataset, { steps: [{ method_id: 'models.regularized.ridge', role: 'regressor', params: { alpha: 0.1 } }], candidates: [{}] });
  const values = async (x) => (await model.predict(x, { sampleIds: query.sample_ids })).outputs[0].predictions[0].values;
  assert.deepEqual(await values(query.x.map((row) => Float64Array.from(row))), await values(query.x));
  await assert.rejects(values(query.x.map((row, i) => (i === 0 ? row.with(0, NaN) : row))), /finite JSON numbers/);
});

test('a choice that cannot be fitted is left out with a warning', {
  skip: !process.env.NIRS4ALL_CORE_CLI || !process.env.N4M_LIBRARY_PATH,
}, async (t) => {
  const fixture = new URL('../../../tests/parity/fixtures/native_stack.json', import.meta.url);
  const { dataset } = JSON.parse(await readFile(fixture, 'utf8'));
  const { mock } = t.mock.method(console, 'warn', () => {});
  // The data has 3 bands.
  const model = await runPipeline(dataset, {
    steps: [{ method_id: 'models.pls.pls_regression', role: 'regressor' }],
    candidates: [{ n_components: 2 }, { n_components: 4 }],
  });
  const [failed, ...others] = model.outcome.score_set.failed_variants;
  assert.equal(others.length, 0);
  assert.match(failed.error, /got 4, fold /);
  assert.notEqual(model.outcome.selected_variant_id, failed.variant_id);
  assert.match(mock.calls.map((call) => call.arguments[0]).join('\n'), /1 of 2 variants failed/);
});

test('native stack fits and replays its saved state', {
  skip: !process.env.NIRS4ALL_CORE_CLI || !process.env.N4M_LIBRARY_PATH,
}, async () => {
  const fixture = new URL('../../../tests/parity/fixtures/native_stack.json', import.meta.url);
  const { dataset, stack, query, cold_predictions: expected } = JSON.parse(await readFile(fixture, 'utf8'));
  await assert.rejects(runPipeline(dataset, { stack: { ...stack, bases: stack.bases.slice(0, 1) } }), /two or more bases/);
  const model = await runPipeline(dataset, { stack }, { operands: {} });
  assert.deepEqual(model.config.stack, stack);
  assert.equal(model.outcome.execution_bundle.refit_artifacts.length, 3);
  const loaded = await NativePipeline.load(model.toNativeJSON());
  const retrained = await loaded.retrain(dataset, { operands: {} });
  for (const candidate of [loaded, retrained]) {
    const replay = await candidate.predict(query.x, { sampleIds: query.sample_ids });
    const [block] = replay.outputs[0].predictions;
    assert.deepEqual(block.sample_ids, query.sample_ids);
    assert.equal(block.values.length, expected.length);
    block.values.forEach(([value], i) => assert.ok(Math.abs(value - expected[i]) < 1e-10));
  }
});
