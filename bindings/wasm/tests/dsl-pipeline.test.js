// A DAG-ML DSL recipe passes through JavaScript unchanged and trains as its written-out candidates.
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { NativePipeline, loadBrowserPipeline, runBrowserPipeline, runPipeline } from '../src/index.js';
import { batteryRuntime } from './node-battery-runtime.mjs';

const fixture = async () => JSON.parse(await readFile(new URL('../../../tests/parity/fixtures/native_stack.json', import.meta.url), 'utf8'));
const scale = 'preprocessing.scaling.standard_scale', ridge = 'models.regularized.ridge', alphas = [10, 0.1, 1];
const dsl = { schema: 'dag-ml.pipeline-dsl.v1',
  dsl: [{ class: `n4m:${scale}` }, { model: { class: `n4m:${ridge}`, params: { alpha: { _or_: alphas } } } }] };
const recipe = { steps: [{ method_id: scale, role: 'transformer', params: {} }, { method_id: ridge, role: 'regressor', params: {} }],
  candidates: alphas.map((alpha) => ({ alpha })) };
const values = (replay) => replay.outputs[0].predictions[0].values;

async function sameModel({ train, load, predict }) {
  const written = await train(recipe), model = await train(dsl);
  // Core adds the defaults of the other keys.
  assert.deepEqual(model.config.pipeline.dsl, dsl.dsl);
  // A DSL recipe also scores the rows of the partition `test`: in each fold, in their two means
  // and in the final model. `steps` with `candidates` leaves these rows out, and says so.
  const reports = (run, test) => run.outcome.score_set.reports.filter(({ partition }) => (partition === 'test') === test).length;
  assert.equal(reports(model, false), reports(written, false));
  assert.deepEqual([reports(model, true), reports(written, true)], [5, 0]);
  const expected = values(await predict(written));
  assert.deepEqual(values(await predict(model)), expected);
  const text = await load.text(model);
  assert.equal(JSON.parse(text).schema, 'nirs4all.native-pipeline.v2');
  const loaded = await load.open(text);
  assert.deepEqual(values(await predict(loaded)), expected);
  return { loaded, expected };
}

test('a DSL recipe trains, loads and retrains in the browser', {
  skip: !(process.env.NIRS4ALL_METHODS_JS && process.env.NIRS4ALL_IO_JS) && 'the Methods and IO packages are required',
}, async () => {
  const runtime = await batteryRuntime(), { dataset, query } = await fixture();
  const input = runtime.io.dataset(dataset).toJSON();
  const rows = runtime.io.Dataset.fromSources({ spectra: query.x }, { sampleIds: query.sample_ids,
    targetNames: input.dataset.target_names, partitions: query.sample_ids.map(() => 'predict') }).toJSON();
  const predict = (model) => model.predict(rows, runtime);
  const { loaded, expected } = await sameModel({ predict, train: (pipeline) => runBrowserPipeline(input, { ...runtime, pipeline }),
    load: { text: (model) => model.export(), open: loadBrowserPipeline } });
  assert.deepEqual(values(await predict(await loaded.retrain(input, runtime))), expected);
  await assert.rejects(runBrowserPipeline(input, { ...runtime, pipeline: { ...dsl, dsl: [{ model: { class: 'sklearn.linear_model.Ridge' } }] } }), /n4m/);
});

test('a DSL recipe trains, loads and retrains with the native host', {
  skip: !(process.env.NIRS4ALL_CORE_CLI && process.env.N4M_LIBRARY_PATH) && 'the native CLI and the Methods library are required',
}, async () => {
  const { dataset, query } = await fixture(), predict = (model) => model.predict(query.x, { sampleIds: query.sample_ids });
  const { loaded, expected } = await sameModel({ predict, train: (pipeline) => runPipeline(dataset, pipeline),
    load: { text: (model) => model.toNativeJSON(), open: (text) => NativePipeline.load(text) } });
  assert.deepEqual(values(await predict(await loaded.retrain(dataset))), expected);
});

test('a run with workers goes on from its checkpoint after a stop', {
  skip: !(process.env.NIRS4ALL_CORE_CLI && process.env.N4M_LIBRARY_PATH) && 'the native CLI and the Methods library are required',
}, async () => {
  const { dataset, query } = await fixture();
  const folder = await mkdtemp(path.join(tmpdir(), 'nirs4all-jobs-')), checkpoint = path.join(folder, 'run.jsonl');
  const predict = async (model) => values(await model.predict(query.x, { sampleIds: query.sample_ids }));
  try {
    const plain = await runPipeline(dataset, dsl), tasks = [];
    const stop = () => { if (tasks.push(1) === 3) throw new Error('enough'); };
    await assert.rejects(runPipeline(dataset, dsl, { checkpoint, nJobs: 2, progress: stop }), /enough/);
    const last = [];
    const model = await runPipeline(dataset, dsl, { checkpoint, nJobs: 2, progress: (task) => last.push(task) });
    assert.equal(last.at(-1).phase, 'REFIT');
    assert.equal(last.at(-1).folds_done, last.at(-1).folds_total);
    assert.deepEqual(model.outcome.score_set, plain.outcome.score_set);
    assert.deepEqual(await predict(model), await predict(plain));
    const other = { ...dsl, dsl: [{ model: { class: `n4m:${ridge}` } }] };
    await assert.rejects(runPipeline(dataset, other, { checkpoint }), /another recipe/);
  } finally { await rm(folder, { recursive: true, force: true }); }
});

test('a model of the native host is explained', {
  skip: !(process.env.NIRS4ALL_CORE_CLI && process.env.N4M_LIBRARY_PATH) && 'the native CLI and the Methods library are required',
}, async () => {
  const { dataset, query } = await fixture(), model = await runPipeline(dataset, dsl);
  const { attributions, prediction, kind } = await model.explain(query.x, { sampleIds: query.sample_ids, explain: { group_width: 1, background_indices: [0] } });
  assert.equal(kind, 'linear_shap');
  attributions[0].forEach(([value]) => assert.ok(Math.abs(value) < 1e-9));
  attributions.forEach((row, i) => {
    const moved = prediction[i][0] - prediction[0][0];
    assert.ok(Math.abs(row.reduce((sum, [value]) => sum + value, 0) - moved) < 1e-9);
  });
});
