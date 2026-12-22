import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { NativePipeline, runMultimodal, runPipeline, tune } from 'nirs4all';

test('native pipeline refuses a contradictory stack request before dispatch', async () => {
  await assert.rejects(runPipeline(null, { stack: {}, steps: [], candidates: [] }), /exactly one/);
});

test('native runs refuse the options they cannot apply', async () => {
  // The native route takes its folds from the dataset and its seeds from the recipe.
  await assert.rejects(runPipeline(null, { steps: [], candidates: [{}] }, { folds: 4, seed: 5 }), /no option folds, seed/);
  await assert.rejects(runMultimodal(null, {}, {}, { fold: 4 }), /no option fold/);
  await assert.rejects(tune(null, { trial: 4 }), /no option trial/);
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
