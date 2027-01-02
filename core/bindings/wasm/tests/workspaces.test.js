// Workspaces, saved results, intervals of any model, charts, several sources and runtimes.
import assert from 'node:assert/strict';
import { mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test, { after, before } from 'node:test';
import * as n4a from '../src/index.js';

const skip = !process.env.NIRS4ALL_CORE_CLI && 'needs NIRS4ALL_CORE_CLI, the program of Core';
const X = Array.from({ length: 30 }, (_, i) => Array.from({ length: 5 }, (_, c) => Math.sin((c * 30 + i + 1) ** 1.5)));
const target = (row) => 2 * row[0] - row[1] + 0.5 * row[2], y = X.map(target), fresh = X.slice(0, 4).map((row) => row.map((value) => value + 0.01));
const ridge = (alpha) => [{ model: n4a.operator('n4m:models.regularized.ridge', { alpha }) }], quiet = { save_artifacts: false };
const predicted = async (model, rows, options) => Array.from(await (await n4a.predict(model, rows, options)).predicted);
const same = async (model, rows, expected) => assert.deepEqual(await predicted(model, rows), expected);

let place, run, expected, unseen;
before(async () => {
  if (skip) return;
  place = mkdtempSync(join(tmpdir(), 'n4a-test-'));
  run = await n4a.run(ridge(0.1), { X, y }, quiet);
  expected = await predicted(run, fresh);
  const rows = X.slice(0, 20).map((row) => row.map((value) => Math.cos(3 * value)));
  unseen = { X: rows, y: rows.map((row, i) => target(row) + X[i][0] / 10), sample_ids: rows.map((_, i) => `n${i}`) };
});
after(() => place && rmSync(place, { recursive: true }));

test('a run stays in its workspace, and another folder can have it', { skip }, async () => {
  const folder = await n4a.set_active_workspace(join(place, 'ws'));
  assert.equal(await n4a.get_active_workspace(), folder);
  const made = await n4a.run(ridge(0.1), { X, y }, { save_charts: false });
  await n4a.run(ridge(100), { X, y }, { save_charts: false });
  const space = await n4a.open_workspace(folder), stored = await space.results(), first = await stored.models.top(1).get(0), id = made.best.run;
  assert.equal((await stored.runs).rows, 2);
  assert.deepEqual([first.run, await first.score()], [id, await made.best.score()]);
  await same(first, fresh, expected);
  await same(await space.results(id), fresh, expected);
  const direct = await n4a.workspace(space, 'predict_matrix', { run: id, x: fresh, sample_ids: ['a', 'b', 'c', 'd'], read_only: true });
  assert.deepEqual(direct.y_pred.flat(), expected);
  const packed = join(place, 'packed.n4a'), copy = join(place, 'copy');
  assert.deepEqual([await space.export(packed), await space.backup(copy)], [packed, copy]);
  for (const other of [await n4a.import_workspace(packed, join(place, 'moved')), await n4a.open_workspace(copy)]) await same((await other.results({ run: id })).best, fresh, expected);
  await assert.rejects(n4a.workspace(space, 'remove_run', { run: id, read_only: true }));
  // A second object does not see what the first one writes: it says so, and is opened again.
  const other = await n4a.open_workspace(folder);
  await space.remove_run(id);
  assert.ok(space.revision > other.revision);
  assert.equal((await (await space.results()).runs).rows, 1);
  await assert.rejects(other.save_recipe('a', ridge(1)), /revision/);
  assert.equal(await space.save_recipe('a', { pipeline: ridge(1 / 3) }, { tags: 'first' }), 'a');
  await assert.rejects(n4a.workspace(space, 'remove_recipe', { recipe_id: 'a', expected_revision: other.revision }), /revision/);
  assert.match(n4a.native_json(await space.recipe('a')), /0\.3333333333333333/);
  for (const [tags, found] of [['first', 1], [['second', 'first'], 1], ['second', 0]]) assert.equal((await space.find_recipes({ tags })).rows, found);
  await space.remove_recipe('a');
  assert.equal((await space.find_recipes()).rows, 0);
  await n4a.set_active_workspace();
  await assert.rejects(n4a.open_workspace(join(place, 'nowhere')));
});

test('a workspace sorts its runs by project, and takes results and predictions', { skip }, async () => {
  const space = await n4a.create_workspace(join(place, 'projects')), other = await n4a.run(ridge(100), { X, y }, quiet);
  const [first] = await space.add(run, 'trial'), [second] = await space.add(await other.save(join(place, 'saved-run')));
  assert.equal(first, run.best.run);
  assert.equal(await (await space.results()).models.length, 2);
  const projects = async () => Object.fromEntries([...await space.projects()].map(({ project, n_runs }) => [project, n_runs]));
  assert.equal((await projects()).trial, 1);
  await space.set_project(second, 'season');
  await space.rename_project('trial', 'field');
  assert.deepEqual(Object.keys(await projects()).sort(), ['field', 'season']);
  assert.deepEqual((await (await space.results({ project: 'field' })).runs).columns.run, [first]);
  assert.equal(await (await space.results(second)).best.score(), await other.best.score());
  assert.equal((await (await space.results({ dataset: 'nothing' })).runs).rows, 0);

  const sample_ids = ['a', 'b', 'c', 'd'], found = await run.predict(fresh, sample_ids);
  await space.save_predictions(found, 'monday', { metadata: { operator: 'north' } });
  assert.deepEqual((await space.saved_predictions()).columns.metadata, [{ operator: 'north' }]);
  const kept = await space.load_predictions('monday');
  assert.deepEqual([Array.from(await kept.predicted), await kept.sample_ids], [expected, sample_ids]);
  await assert.rejects(async () => (await space.load_predictions('tuesday')).predicted, /tuesday/);

  // The scores stay after the predictions are removed.
  const model = run.best.id, length = async () => (await space.results(first)).best.predictions().length, before = await length();
  await space.remove_predictions(first, model, true);
  assert.equal(await length(), before);
  await space.remove_predictions({ run: first, models: model });
  await assert.rejects(length());
  assert.equal(await (await space.results(first)).best.score(), await run.best.score());

  const all = await n4a.create_workspace(join(place, 'all'));
  await all.merge(space);
  assert.equal((await (await all.results()).runs).rows, 2);
  assert.ok((await all.index()).runs.length);
  assert.deepEqual(await all.records('note'), []);
  all.close();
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
  const found = await n4a.predict_calibrated(calibration, await n4a.predictions([10, 20], { sample_ids: ['a', 'b'] }));
  (await found.intervals).columns.upper.forEach((value, i) => assert.ok(Math.abs(value - [11.7, 21.7][i]) < 1e-9));
  assert.match(JSON.stringify(await n4a.conformal_metrics(found, [10, 30])), /0\.5/);
  await assert.rejects(async () => n4a.conformal_metrics(await n4a.predictions([1]), [1]), /no calibration/);
  const classes = truth.map((_, i) => 'ab'[i % 2]), proba = truth.map((_, i) => (i % 2 ? [0.2, 0.8] : [0.9, 0.1]));
  const sets = await n4a.calibrate_predictions(classes, proba, unseen.sample_ids, { coverages: 0.8, classes: ['a', 'b'] });
  assert.equal((await n4a.apply_calibration(sets, proba.slice(0, 2), ['x', 'y'])).results[0].sets.length, 2);
  const given = await n4a.predictions(null, { sample_ids: ['x', 'y'], probabilities: proba.slice(0, 2), classes: ['a', 'b'] });
  const { columns } = await (await n4a.predict_calibrated(sets, given)).class_sets;
  assert.deepEqual([new Set(columns.sample_ids), new Set(columns.class)], [new Set(['x', 'y']), new Set(['a', 'b'])]);
});

test('rows without names are known in their dataset, and a matrix has the names of its metadata', { skip }, async () => {
  const bare = { X: unseen.X, y: unseen.y }, calibration = await n4a.calibrate(run, bare, { coverages: 0.8 });
  await assert.rejects(n4a.predict_calibrated(calibration, await n4a.predict(run, bare)), /20 samples or units were used to calibrate/);
  await assert.rejects(n4a.predict_calibrated(await n4a.calibrate_predictions([1], [1], ['predict:3'], { coverages: 0.5 }), await n4a.predict(run, fresh, { sample_ids: ['predict:1', 'predict:2', 'predict:3', 'predict:4'] })), /used to calibrate: predict:3/);
  const others = await n4a.predict_calibrated(calibration, await n4a.predict(run, { X: fresh, y: fresh.map(target) }));
  assert.equal((await n4a.conformal_metrics(others, fresh.map(target))).length, 1);
  const named = { X: fresh, metadata: { sample_id: ['a', 'b', 'c', 'd'] } };
  assert.deepEqual(await (await n4a.predict(run, named)).sample_ids, ['a', 'b', 'c', 'd']);
  assert.deepEqual(await (await n4a.predict(run, { ...named, sample_ids: ['e', 'f', 'g', 'h'] })).sample_ids, ['e', 'f', 'g', 'h']);
});

test('saved results are a folder that opens with its model', { skip }, async () => {
  const saved = await run.save(join(place, 'results')), opened = await n4a.open_results(saved);
  assert.equal(await opened.best.score(), await run.best.score());
  await same(opened, fresh, expected);
  // A changed file is refused.
  const [file] = readdirSync(saved, { recursive: true }).filter((name) => /predictions[^/]*\.parquet$/.test(name)).map((name) => join(saved, name)), bytes = readFileSync(file);
  bytes[bytes.length >> 1] ^= 1;
  writeFileSync(file, bytes);
  await assert.rejects(async () => { for (const partition of ['cv', 'train']) await (await n4a.open_results(saved)).best.predictions(partition).predicted; });
});

test('a chart is numbers or a picture', { skip }, async () => {
  assert.equal(typeof await run.best.chart('measured_predicted'), 'object');
  assert.match(readFileSync(await run.best.chart('measured_predicted', join(place, 'o.svg')), 'utf8'), /<svg/);
  assert.match(await run.models.chart('top_models', { format: 'svg' }), /<svg/);
  assert.ok(statSync(await n4a.chart('spectra', { dataset: { X, y }, file: join(place, 's.png') })).size > 1000);
  // An explanation keeps the measured values only when it is asked to.
  assert.equal(typeof await n4a.chart('spectral', { explanation: await run.explain(fresh, { n_permutations: 3, include_rows: true }) }), 'object');
  await assert.rejects(n4a.chart('spectral', { explanation: await run.explain(fresh, { n_permutations: 3 }) }), /include_rows/);
  await assert.rejects(run.models.chart('no_such_chart'), /no_such_chart/);
  await assert.rejects(n4a.chart('no_such_chart', { dataset: { X, y } }), /no_such_chart/);
});

test('several sources give the ridge of the sources side by side', { skip }, async () => {
  const several = (rows, y) => n4a.dataset({ nir: rows.map((row) => row.slice(0, 3)), vis: rows.map((row) => row.slice(3)) }, y);
  const model = await n4a.run(ridge(0.1), await several(X, y), quiet);
  (await predicted(model, await several(fresh))).forEach((value, i) => assert.ok(Math.abs(value - expected[i]) < 1e-10));
});

test('every command of Core has its answer', { skip }, async () => {
  assert.match(await n4a.command('help'), /run/);
  assert.ok((await n4a.command('methods-manifest', { methods_library: process.env.N4M_LIBRARY_PATH })).methods.length);
});
