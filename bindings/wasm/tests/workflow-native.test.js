import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { gunzipSync } from 'node:zlib';
import { fileURLToPath, pathToFileURL } from 'node:url';
import test from 'node:test';
import * as dag from 'dag-ml-wasm';
import { calibrate, predictCalibrated } from '../src/conformal.js';
import { Workflow, run, predict, retrain, exportWorkflow, load, workflowRecipe } from '../src/workflow.js';

const methodsPath = process.env.NIRS4ALL_METHODS_JS;
const ioPath = process.env.NIRS4ALL_IO_JS;
const qualified = Boolean(methodsPath && ioPath);

function record(X, y, ids) {
  return { schema: 'nirs4all.dataset.v1', schema_version: 1, origin_ids: ids, fold_ids: ids.map(() => null), dataset: {
    schema: 'nirs4all.multimodal-dataset', schema_version: 1, name: 'workflow-fixture', sample_ids: ids,
    sources: [{ name: 'spectra', sample_ids: ids, representation_id: 'signal_1d', axes: ['sample', 'wavelength'],
      feature_names: null, axis_units: {}, axis_coordinates: {}, array: { dtype: 'float64', shape: [X.length, 7], values: X } }],
    y: y ? { dtype: 'float64', shape: [y.length], values: y } : null, groups: null,
    partitions: { dtype: '<U7', shape: [ids.length], values: ids.map(() => y ? 'train' : 'predict') },
  } };
}

test('run and retrain refuse an option that they do not know, before any work', async () => {
  const refusal = { name: 'TypeError', message: /^Unknown option component\. The options are sourceId, components, / };
  await assert.rejects(run({}, { component: [2, 3] }), refusal);
  const config = { sourceId: 'spectra', components: [1, 2], preprocessing: 'raw', folds: 2, seed: 91, inputSampleIds: [] };
  await assert.rejects(retrain(new Workflow(new Uint8Array(), {}, config), {}, { component: [2, 3] }), refusal);
  // The configuration of a workflow is accepted as it is: the refusal comes from the dataset.
  await assert.rejects(run({}, config), (error) => !/Unknown option/.test(error.message));
});

test('native signed unsafe-seed archive is refused at public load', {
  skip: !process.env.NIRS4ALL_UNSAFE_SEED_ARCHIVE,
}, async () => {
  dag.initSync({ module: fs.readFileSync(new URL(import.meta.resolve('dag-ml-wasm/dag_ml_wasm_bg.wasm'))) });
  await assert.rejects(load(new Uint8Array(fs.readFileSync(process.env.NIRS4ALL_UNSAFE_SEED_ARCHIVE)), { dagMl: dag }),
    /seed must be a nonnegative safe integer/);
});

test('native candidates select OOF, refit, export, fresh replay and retrain', { skip: !qualified }, async () => {
  const methods = await import(pathToFileURL(methodsPath)), io = await import(pathToFileURL(ioPath));
  dag.initSync({ module: fs.readFileSync(new URL(import.meta.resolve('dag-ml-wasm/dag_ml_wasm_bg.wasm'))) });
  const X = Array.from({ length: 12 }, (_, row) => Array.from({ length: 7 }, (_, col) => Math.sin((row + 1) * (col + 1) * 0.13) + row * 0.11 + col * 0.2));
  const y = X.map((row, i) => 2 * row[0] - row[2] + i * 0.13), ids = X.map((_, i) => `s${i}`);
  const options = { dagMl: dag, methods, io, components: [1, 2], seed: 17, folds: 3 };
  assert.throws(() => { workflowRecipe.steps[1].params.window_length = 7; }, TypeError);
  const originalFit = methods.RolePipeline.prototype.fit;
  let invalidFitCalls = 0;
  methods.RolePipeline.prototype.fit = () => {
    invalidFitCalls++;
    throw new Error('Invalid public seed or fold count reached native FIT');
  };
  try {
    for (const seed of [Number.MAX_SAFE_INTEGER + 1, -1, 0.5, NaN, Infinity, '91']) {
      await assert.rejects(run(record(X, y, ids), { ...options, seed }), /seed must be a nonnegative safe integer/);
    }
    for (const folds of [0, 1, 2.5, Number.MAX_SAFE_INTEGER + 1]) {
      await assert.rejects(run(record(X, y, ids), { ...options, folds }), /folds must be a safe integer/);
    }
    assert.equal(invalidFitCalls, 0);
  } finally { methods.RolePipeline.prototype.fit = originalFit; }
  const fittedRows = [];
  methods.RolePipeline.prototype.fit = function (matrix, ...rest) {
    fittedRows.push(matrix.rows);
    return originalFit.call(this, matrix, ...rest);
  };
  let workflow;
  try { workflow = await run(record(X, y, ids), options); }
  finally { methods.RolePipeline.prototype.fit = originalFit; }
  // Rows are dealt to the folds in dataset order, although s10 sorts before s2.
  const { folds } = workflow.outcome.effective_plan.fold_set;
  assert.deepEqual(folds.map((fold) => [...fold.validation_sample_ids].sort()),
    folds.map((_, k) => ids.filter((_, i) => i % folds.length === k).sort()));
  // Row positions refer to the caller's rows.
  for (const row of workflow.predictions()) {
    assert.deepEqual(row.sample_indices, row.sample_ids.map((id) => ids.indexOf(id)));
    if (row.y_true.length > 0) assert.deepEqual(row.y_true, row.sample_ids.map((id) => y[ids.indexOf(id)]));
  }
  // A workflow built by hand reads its results from the outcome.
  const byHand = new Workflow(workflow.archive, workflow.outcome, workflow.config);
  for (const read of ['compare', 'predictions', 'summary']) assert.deepEqual(byHand[read](), workflow[read]());
  assert.equal(workflow.outcome.variant_oof_averages.length, 1);
  assert.equal(workflow.outcome.effective_plan.variants.length, 2);
  assert.equal(workflow.outcome.oof_averages[0].predictions.unit_ids.length, 12);
  assert.equal(workflow.outcome.execution_bundle.selections && Object.keys(workflow.outcome.execution_bundle.selections).length, 1);
  assert.equal(workflow.outcome.execution_bundle.refit_artifacts.length, 1);
  // Two candidates in three folds, then the refit. The folds of the winner are not fitted again.
  assert.deepEqual(fittedRows.sort((a, b) => a - b), [8, 8, 8, 8, 8, 8, 12]);
  assert.equal(workflow.summary().variantIds.length, 2);
  assert.ok(workflow.predictions().length > 0);
  const heldout = record(X.slice(0, 2), null, ['fresh1', 'fresh2']);
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'nirs4all-workflow-'));
  try {
    const exported = exportWorkflow(workflow), filename = path.join(directory, 'workflow.json');
    fs.writeFileSync(filename, JSON.stringify(exported));
    workflow = null;
    const loaded = await load(JSON.parse(fs.readFileSync(filename)));
    const rawLoaded = await load(loaded.archive, options);
    assert.deepEqual(rawLoaded.config, loaded.config);
    await assert.rejects(load(loaded.archive, { ...options, preprocessing: 'msc' }), /raw or snv_savgol/);
    methods.RolePipeline.prototype.fit = () => { throw new Error('Prediction must never fit'); };
    let replay;
    try { replay = await predict(loaded, heldout, options); }
    finally { methods.RolePipeline.prototype.fit = originalFit; }
    assert.deepEqual(replay.outputs[0].predictions[0].sample_ids, ['fresh1', 'fresh2']);
    assert.ok(replay.outputs[0].predictions[0].values.flat().every(Number.isFinite));
    const badSchema = structuredClone(heldout); badSchema.dataset.sources[0].axis_units.wavelength = 'nm';
    await assert.rejects(predict(loaded, badSchema, options), /schema differs/);
    const reordered = structuredClone(heldout); reordered.dataset.sources[0].feature_names = ['b', 'a', 'c', 'd', 'e', 'f', 'g'];
    await assert.rejects(predict(loaded, reordered, options), /schema differs/);
    const script = `import fs from 'node:fs';
      import * as dag from ${JSON.stringify(import.meta.resolve('dag-ml-wasm'))};
      import * as methods from ${JSON.stringify(pathToFileURL(methodsPath).href)};
      import * as io from ${JSON.stringify(pathToFileURL(ioPath).href)};
      import {load,predict} from ${JSON.stringify(new URL('../src/workflow.js', import.meta.url).href)};
      dag.initSync({module:fs.readFileSync(${JSON.stringify(fileURLToPath(import.meta.resolve('dag-ml-wasm/dag_ml_wasm_bg.wasm')))})});
      methods.RolePipeline.prototype.fit=()=>{throw Error('Fresh replay cannot fit')};
      const w=await load(fs.readFileSync(${JSON.stringify(filename)},'utf8'));
      const out=await predict(w,${JSON.stringify(heldout)},{dagMl:dag,methods,io});
      console.log(JSON.stringify(out.outputs[0].predictions[0].values));`;
    const fresh = spawnSync(process.execPath, ['--input-type=module', '-e', script], { encoding: 'utf8' });
    assert.equal(fresh.status, 0, fresh.stderr);
    assert.deepEqual(JSON.parse(fresh.stdout.trim()), replay.outputs[0].predictions[0].values);
    const newRun = await retrain(loaded, record(X, y.map(value => value + 1), ids), {
      ...options, runId: undefined, components: undefined, seed: undefined, folds: undefined, sourceId: undefined });
    assert.notEqual(newRun.outcome.outcome_fingerprint, loaded.outcome.outcome_fingerprint);
    assert.notEqual(newRun.outcome.run_id, loaded.outcome.run_id);
    assert.deepEqual(newRun.config.components, loaded.config.components);
    assert.equal(newRun.config.seed, 17);
    assert.equal(newRun.config.folds, 3);
    const bad = structuredClone(exported); bad.archive[0] ^= 1;
    await assert.rejects(load(bad));
    const badOutcome = structuredClone(exported); badOutcome.outcome.selected_variant_id = 'variant:invented';
    await assert.rejects(load(badOutcome), /differs/);
    const badConfig = structuredClone(exported); badConfig.config.components = [3, 4];
    await assert.rejects(load(badConfig), /differs/);
  } finally { fs.rmSync(directory, { recursive: true, force: true }); }
});

test('Savitzky-Golay archives written with the mirror default replay as fitted and retrain with the same edges', { skip: !qualified }, async () => {
  const methods = await import(pathToFileURL(methodsPath)), io = await import(pathToFileURL(ioPath));
  dag.initSync({ module: fs.readFileSync(new URL(import.meta.resolve('dag-ml-wasm/dag_ml_wasm_bg.wasm'))) });
  assert.deepEqual(workflowRecipe.steps[1].params, { window_length: 5, polyorder: 2, mode: 'interp' });
  const X = Array.from({ length: 12 }, (_, row) => Array.from({ length: 7 }, (_, col) => Math.sin((row + 1) * (col + 1) * 0.13) + row * 0.11 + col * 0.2));
  const y = X.map((row, i) => 2 * row[0] - row[2] + i * 0.13), ids = X.map((_, i) => `s${i}`);
  const options = { dagMl: dag, methods, io }, heldout = record(X.slice(0, 2), null, ['fresh1', 'fresh2']);
  // Written by the 0.11.0 client on these rows (components 1 and 2, seed 17, three folds), with its own predictions below.
  const archive = new Uint8Array(gunzipSync(fs.readFileSync(new URL('./fixtures/workflow-mirror-0.11.0.n4a.gz', import.meta.url))));
  const archived = await load(archive, options);
  const values = (await predict(archived, heldout, options)).outputs[0].predictions[0].values.flat();
  [0.0047884327683453964, -0.23681843851069936].forEach((expected, i) => assert.ok(Math.abs(values[i] - expected) <= 1e-12, `${values[i]}`));
  // The same rows give the same model, so the same edges. With interp edges the values differ by more than 0.1.
  const again = (await predict(await retrain(archived, record(X, y, ids), options), heldout, options)).outputs[0].predictions[0].values.flat();
  again.forEach((value, i) => assert.ok(Math.abs(value - values[i]) <= 1e-10, `${value} ${values[i]}`));

  // A new workflow on these rows smooths with interp edges, as a direct Methods fit of the selected model.
  const current = await run(record(X, y, ids), { ...options, components: [1, 2], seed: 17, folds: 3 });
  const interp = (await predict(current, heldout, options)).outputs[0].predictions[0].values.flat();
  const [{ value: n_components }] = current.outcome.parameter_patches;
  const direct = methods.RolePipeline.fromSteps(['n4m:preprocessing.scatter.snv',
    { class: 'n4m:preprocessing.derivatives.savitzky_golay', params: { window_length: 5, polyorder: 2, mode: 'interp' } },
    { class: 'n4m:models.pls.pls_regression', params: { n_components } }]);
  const matrix = (rows) => ({ data: Float64Array.from(rows.flat()), rows: rows.length, cols: rows[0].length });
  try {
    direct.fit(matrix(X), Float64Array.from(y));
    [...direct.predict(matrix(X.slice(0, 2))).data].forEach((expected, i) => {
      assert.ok(Math.abs(interp[i] - expected) <= 1e-10, `${interp[i]} ${expected}`);
      assert.ok(Math.abs(interp[i] - values[i]) > 0.1, `${interp[i]} ${values[i]}`);
    });
  } finally { direct.dispose(); }
});

const { NIRS4ALL_CORE_CLI: cli, N4M_LIBRARY_PATH: library } = process.env;
test('the native hosts predict with the archives of JavaScript run', { skip: !(qualified && cli && library) }, async () => {
  const methods = await import(pathToFileURL(methodsPath)), io = await import(pathToFileURL(ioPath));
  dag.initSync({ module: fs.readFileSync(new URL(import.meta.resolve('dag-ml-wasm/dag_ml_wasm_bg.wasm'))) });
  const X = Array.from({ length: 24 }, (_, row) => Array.from({ length: 7 }, (_, col) => Math.sin((row + 1) * (col + 1) * 0.13) + row * 0.11 + col * 0.2));
  const y = X.map((row, i) => 2 * row[0] - row[2] + i * 0.13), options = { dagMl: dag, methods, io };
  const rows = (first, last, labels) => record(X.slice(first, last), labels && y.slice(first, last), X.slice(first, last).map((_, i) => `r${first + i}`));
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'nirs4all-js-archive-'));
  const native = (operation, archive, flags, input) => {
    const files = { archive: 'model.n4a', input: 'input.json', output: 'output.json' };
    fs.rmSync(path.join(directory, files.output), { force: true });
    fs.writeFileSync(path.join(directory, files.archive), archive);
    if (input) fs.writeFileSync(path.join(directory, files.input), JSON.stringify(input)); else delete files.input;
    const done = spawnSync(cli, [operation, ...Object.entries({ ...files, ...flags }).flatMap(([name, value]) => [`--${name}`, value])], { cwd: directory, encoding: 'utf8' });
    return done.status === 0 ? JSON.parse(fs.readFileSync(path.join(directory, files.output))) : done.stderr;
  };
  const same = (actual, expected) => {
    assert.equal(actual.length, expected.length);
    actual.forEach((value, i) => assert.ok(Math.abs(value - expected[i]) <= 1e-9, `${value} ${expected[i]}`));
  };
  const values = (replay) => replay.outputs[0].predictions[0].values.flat();
  const runtime = { 'methods-library': library, 'run-id': 'run:js-archive' }, refused = /saved by JavaScript run\(\).*JavaScript calibrates and retrains it/;
  const query = { sample_ids: ['r20', 'r21', 'r22', 'r23'], x: X.slice(20) };
  try {
    const trained = [];
    for (const preprocessing of ['raw', 'snv_savgol']) trained.push(await run(rows(0, 12, true), { ...options, preprocessing }));
    // Written before Savitzky-Golay declared its edges.
    trained.push(await load(new Uint8Array(gunzipSync(fs.readFileSync(new URL('./fixtures/workflow-mirror-0.11.0.n4a.gz', import.meta.url)))), options));
    for (const model of trained) {
      const replay = native('workflow-predict', model.archive, runtime, query);
      assert.equal(typeof replay, 'object', replay);
      same(values(replay), values(await predict(model, rows(20, 24), options)));
      assert.match(native('workflow-predict', model.archive, runtime, { ...query, x: query.x.map((row) => row.slice(1)) }), /the model has 7 features, X has 6/);
      assert.match(native('workflow-load', model.archive, {}), refused);
    }
    const cohort = rows(12, 20, true);
    assert.match(native('conformal-calibrate', trained[1].archive, { ...runtime, 'source-id': 'spectra', destination: 'calibrated.n4a',
      coverages: '[0.8]', 'small-sample-policy': '"error"' }, cohort), refused);
    const calibrated = await calibrate(trained[1], cohort, { ...options, coverages: [0.8] });
    const expected = await predictCalibrated(calibrated, rows(20, 24), options);
    const actual = native('conformal-predict', calibrated.archive, runtime, query);
    assert.equal(typeof actual, 'object', actual);
    const bounds = ({ point_prediction: point, interval_block: block }) => [point.values.flat(), ...['lower', 'upper'].map((side) => block.intervals[0].cells.flat().map((cell) => cell[side]))];
    bounds(actual).forEach((side, i) => same(side, bounds(expected)[i]));
  } finally { fs.rmSync(directory, { recursive: true, force: true }); }
});
