// Workspaces, experiments, intervals of any model, charts, several sources and runtimes.
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test, { after, before } from 'node:test';
import * as n4a from '../src/index.js';

const skip = !process.env.NIRS4ALL_CORE_CLI && 'needs NIRS4ALL_CORE_CLI, the program of Core';
const X = Array.from({ length: 30 }, (_, i) => Array.from({ length: 5 }, (_, c) => Math.sin((c * 30 + i + 1) ** 1.5)));
const target = (row) => 2 * row[0] - row[1] + 0.5 * row[2], y = X.map(target), fresh = X.slice(0, 4).map((row) => row.map((value) => value + 0.01));
const ridge = (alpha) => [{ model: n4a.operator('n4m:models.regularized.ridge', { alpha }) }], quiet = { save_artifacts: false };
const same = async (model, rows, expected) => assert.deepEqual((await n4a.predict(model, rows)).y_pred, expected);

let place, run, expected, unseen;
before(async () => {
  if (skip) return;
  place = mkdtempSync(join(tmpdir(), 'n4a-test-'));
  run = await n4a.run(ridge(0.1), { X, y }, quiet);
  expected = (await n4a.predict(run, fresh)).y_pred;
  const rows = X.slice(0, 20).map((row) => row.map((value) => Math.cos(3 * value)));
  unseen = { X: rows, y: rows.map((row, i) => target(row) + X[i][0] / 10), sample_ids: rows.map((_, i) => `n${i}`) };
});
after(() => place && rmSync(place, { recursive: true }));

test('a run stays in its workspace, and another folder can have it', { skip }, async () => {
  const folder = await n4a.set_active_workspace(join(place, 'ws'));
  assert.equal(await n4a.get_active_workspace(), folder);
  const { run_id } = await n4a.run(ridge(0.1), { X, y }, { save_charts: false }), space = await n4a.open_workspace(folder);
  await same(await n4a.model(space, (await n4a.results(space))[0]), fresh, expected);
  const direct = await n4a.workspace(space, 'predict_matrix', { run_id, x: fresh, sample_ids: ['a', 'b', 'c', 'd'], read_only: true });
  assert.deepEqual(direct.y_pred.flat(), expected);
  await n4a.workspace(space, 'pack', { destination: join(place, 'packed.n4a') });
  await same(await n4a.model(await n4a.import_workspace(join(place, 'packed.n4a'), join(place, 'moved')), run_id), fresh, expected);
  await assert.rejects(n4a.workspace(space, 'remove_run', { run_id, read_only: true }));
  const { revision } = await n4a.open_workspace(folder);
  await n4a.workspace(space, 'remove_run', { run_id, expected_revision: revision });
  await n4a.workspace(space, 'save_recipe', { recipe_id: 'a', pipeline: { pipeline: ridge(1 / 3) } });
  await assert.rejects(n4a.workspace(space, 'remove_recipe', { recipe_id: 'a', expected_revision: revision }), /revision/);
  assert.match(n4a.native_json(await n4a.workspace(space, 'read_recipe', { recipe_id: 'a' })), /0\.3333333333333333/);
  await n4a.set_active_workspace();
  await assert.rejects(n4a.open_workspace(join(place, 'nowhere')));
});

test('a workspace keeps calibrations and reports', { skip }, async () => {
  const kept = await n4a.create_workspace(join(place, 'records'), 'records');
  const calibration = await n4a.calibrate(run, unseen, { coverages: [0.5, 0.8] });
  const stale = await n4a.open_workspace(kept.path);
  const id = await n4a.save_workspace_calibrated_result(kept, calibration, { name: 'first', metadata: { site: 'north' } });
  await assert.rejects(n4a.load_workspace_calibrated_result(stale, id), /revision/);
  await assert.rejects(n4a.save_workspace_calibrated_result(stale, calibration), /revision/);
  assert.deepEqual(await n4a.load_workspace_calibrated_result(kept, id), calibration);
  const report = await n4a.robustness(run, unseen, { kind: 'spectral_offset', severity: 1 });
  assert.equal(await n4a.save_workspace_robustness_report(kept, report, { robustness_id: 'offset' }), 'offset');
  assert.deepEqual(await n4a.robustness_rows(await n4a.load_workspace_robustness_report(kept, 'offset')), await n4a.robustness_rows(report));
  await assert.rejects(n4a.load_workspace_robustness_report(kept, 'other'), /other/);
});

test('any prediction has intervals or class sets', { skip }, async () => {
  // 1.7 is the 17th of the 20 errors.
  const truth = X.slice(0, 20).map(([value]) => value);
  const calibration = await n4a.calibrate_predictions(truth, truth.map((value, i) => value + (i + 1) / 10), unseen.sample_ids, { coverages: 0.8 });
  const large = await n4a.calibrate_predictions([1e308, 1e308], [0, 0], ['a', 'b'], { coverages: 0.5, training_ids: [] });
  assert.equal(large.calibrators[0]['[]'].scores[0], 1e308);
  const found = await n4a.predict_calibrated(calibration, [10, 20], { sample_ids: ['a', 'b'] });
  found.intervals[0].upper.forEach((value, i) => assert.ok(Math.abs(value - [11.7, 21.7][i]) < 1e-9));
  assert.match(JSON.stringify(await n4a.conformal_metrics(found, [10, 30])), /0\.5/);
  await assert.rejects(n4a.predict_calibrated(calibration, [10, 20]), /sample_ids/);
  const classes = truth.map((_, i) => 'ab'[i % 2]), proba = truth.map((_, i) => (i % 2 ? [0.2, 0.8] : [0.9, 0.1]));
  const sets = await n4a.calibrate_predictions(classes, proba, unseen.sample_ids, { coverages: 0.8, classes: ['a', 'b'] });
  assert.equal((await n4a.apply_calibration(sets, proba.slice(0, 2), ['x', 'y'])).results[0].sets.length, 2);
});

test('rows without names are known in their dataset, and a matrix has the names of its metadata', { skip }, async () => {
  const bare = { X: unseen.X, y: unseen.y }, calibration = await n4a.calibrate(run, bare, { coverages: 0.8 });
  await assert.rejects(n4a.predict_calibrated(calibration, await n4a.predict(run, bare)), /20 samples or units were used to calibrate/);
  await assert.rejects(n4a.predict_calibrated(await n4a.calibrate_predictions([1], [1], ['predict:3'], { coverages: 0.5 }), await n4a.predict(run, fresh), { sample_ids: ['predict:1', 'predict:2', 'predict:3', 'predict:4'] }), /used to calibrate: predict:3/);
  const others = await n4a.predict_calibrated(calibration, await n4a.predict(run, { X: fresh, y: fresh.map(target) }));
  assert.equal((await n4a.conformal_metrics(others, fresh.map(target))).length, 1);
  const named = { X: fresh, metadata: { sample_id: ['a', 'b', 'c', 'd'] } };
  assert.deepEqual((await n4a.predict(run, named)).sample_ids, ['a', 'b', 'c', 'd']);
  assert.deepEqual((await n4a.predict(run, { ...named, sample_ids: ['e', 'f', 'g', 'h'] })).sample_ids, ['e', 'f', 'g', 'h']);
});

test('an experiment is a folder that opens with its results and its model', { skip }, async () => {
  const saved = await n4a.save_experiment(run, join(place, 'experiment')), opened = await n4a.open_experiment(saved.path);
  assert.equal(n4a.native_json(opened), n4a.native_json(saved));
  const [one, two] = await Promise.all([run, opened].map((from) => n4a.results(from, 'best')));
  assert.equal(one.cv.val_score, two.cv.val_score);
  await same(opened.model, fresh, expected);
});

test('a chart is numbers or a picture', { skip }, async () => {
  assert.equal(typeof await n4a.chart('observed_predicted', { result: run }), 'object');
  assert.match(readFileSync(await n4a.chart('observed_predicted', { result: run, file: join(place, 'o.svg') }), 'utf8'), /<svg/);
  assert.ok(statSync(await n4a.chart('spectra', { dataset: { X, y }, file: join(place, 's.png') })).size > 1000);
  await assert.rejects(n4a.chart('no_such_chart', { result: run }), /no_such_chart/);
});

test('several sources give the ridge of the sources side by side', { skip }, async () => {
  const several = (rows, y) => n4a.dataset({ nir: rows.map((row) => row.slice(0, 3)), vis: rows.map((row) => row.slice(3)) }, y);
  const policies = ['nir', 'vis'].map((source_id) => ({ source_id, encoder: 'identity', missing_policy: 'reject' }));
  const recipe = { steps: [{ method_id: 'models.regularized.ridge', role: 'regressor' }], candidates: [{ alpha: 0.1 }] };
  const model = await n4a.run_multimodal(await several(X, y), recipe, policies), { y_pred: found } = await n4a.predict(model, await several(fresh));
  found.forEach((value, i) => assert.ok(Math.abs(value - expected[i]) < 1e-10));
  await same(await n4a.load_model(await n4a.export(model, join(place, 'several.json'))), await several(fresh), found);
  const turned = await n4a.predict(await n4a.retrain(model, await several(X, y.map((value) => -value))), await several(fresh));
  turned.y_pred.forEach((value, i) => assert.ok(Math.abs(value + found[i]) < 1e-10));
});

test('every command of Core has its answer, and the runtimes name what is missing', { skip }, async () => {
  assert.match(await n4a.command('help'), /run/);
  assert.ok((await n4a.command('methods-manifest', { methods_library: process.env.N4M_LIBRARY_PATH })).methods.length);
  const absent = join(place, 'absent');
  for (const call of [() => n4a.resolve_python_runtime({}, absent, absent, absent), () => n4a.resolve_r_runtime({}, absent), () => n4a.prepare_python_runtime({}, absent, absent, absent, absent),
    () => n4a.prepare_r_runtime({}, absent, absent), () => n4a.bind_training_runtimes(absent, {}), () => n4a.restore_runtimes(absent, {}, absent)]) await assert.rejects(call());
});
