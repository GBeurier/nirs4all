import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { NativePipeline, runPipeline } from 'nirs4all';

test('native pipeline refuses a contradictory stack request before dispatch', async () => {
  await assert.rejects(runPipeline(null, { stack: {}, steps: [], candidates: [] }), /exactly one/);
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
