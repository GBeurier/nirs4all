// The functions on the result of a run, against the answers of the Python SDK on the same files:
// conformance/functions, whose derive.py writes them.
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test, { after, before } from 'node:test';
import * as n4a from '../src/index.js';

const skip = !process.env.NIRS4ALL_CORE_CLI && 'needs NIRS4ALL_CORE_CLI, the program of Core';
const text = (name) => readFileSync(new URL(`../../../conformance/functions/${name}.json`, import.meta.url), 'utf8');
const cases = JSON.parse(text('cases')), { expected: wanted, recipes } = cases;
const exact = (value) => JSON.parse(value, (_, one, { source }) => (typeof one === 'number' ? JSON.rawJSON(source) : one));
const quiet = { save_artifacts: false };
const rmse = (item) => item.metrics[0].metrics.rmse;
function close(found, expected, relative = 1e-9) {
  const [a, b] = [found, expected].map((values) => [values].flat(Infinity));
  assert.equal(a.length, b.length);
  a.forEach((value, i) => assert.ok(Math.abs(value - b[i]) <= relative * Math.max(1, Math.abs(b[i])), `${value} is not ${b[i]}`));
}
const predicts = async (model, data, expected) => close((await n4a.predict(model, data)).y_pred, expected);

let place, runs, rows, best, file;
before(async () => {
  if (skip) return;
  place = mkdtempSync(join(tmpdir(), 'n4a-test-'));
  const { search, failing } = exact(text('cases')).recipes;
  runs = await n4a.run([search, failing], text('train'), quiet);
  rows = await n4a.results(runs);
  best = await n4a.model(runs, rows[0]);
  file = await n4a.export(best, join(place, 'model.n4a'));
});
after(() => place && rmSync(place, { recursive: true }));

test('several recipes give one table, with the failures and the notices', { skip }, async () => {
  assert.deepEqual(runs.failed.map(({ pipeline, dataset, error }) => ({ pipeline, dataset, error })), wanted.failed);
  const { notices, warnings } = await n4a.results(runs, 'notes');
  assert.deepEqual([notices, warnings], [wanted.notices, wanted.warnings]);
  for (const [i, top] of wanted.top.entries()) {
    close(rows[i].rank_score, top.rank_score);
    assert.deepEqual([rows[i].variant_id, rows[i].params], [top.variant_id, top.params]);
    assert.equal(rows[i].y_pred.length, rows[i].sample_ids.length);
  }
  assert.equal((await n4a.results(runs, 'best')).final.variant_id, wanted.best_variant);
  assert.equal((await n4a.results(runs, 'query', { filters: { partition: 'val', fold_id: 'avg' } }))[0].partition, 'val');
  assert.ok((await n4a.results(runs, 'report')).length);
  const [first, second] = wanted.top.map(({ variant_id }) => ({ variant_id }));
  assert.ok('difference' in (await n4a.results(runs, 'compare', { rows: [first, second] }))[0]);
  assert.ok((await n4a.results(runs, 'summary', { by: 'model_name', metrics: 'rmse' }))[0].count > 1);
  await assert.rejects(n4a.results(runs, 'worst'), /unknown variant .worst./);
});

test('each model predicts, also from its record and from its file', { skip }, async () => {
  const overall = await n4a.model(runs);
  assert.deepEqual([overall.run.random_state.seed, overall.outcome.selected_variant_id], [wanted.seed, wanted.best_variant]);
  for (const source of [runs, await n4a.export(runs), await n4a.export(runs, join(place, 'run.n4a'))])
    await predicts(await n4a.model(source, rows[1]), text('new'), wanted.predict.second);
  const [fold] = await n4a.results(runs, 'query', { filters: { partition: 'val', fold_id: 'fold0' } });
  await assert.rejects(n4a.model(runs, fold), /no model of a single fold/);
  const bytes = await n4a.export(best), record = await n4a.export(best, join(place, 'model.json'));
  for (const model of [runs, best, file, bytes, record, await n4a.load_session(file)]) await predicts(model, text('new'), wanted.predict.best);
  for (const model of [best, file]) close((await n4a.explain(model, text('new'), { method: 'linear' })).attributions, wanted.explain);
  assert.ok((await n4a.inspect_n4a(file)) && (await n4a.inspect_n4a(bytes)));
});

test('a transfer keeps the fitted steps', { skip }, async () => {
  const moved = await n4a.retrain(best, text('calibration'), { mode: 'transfer' });
  await predicts(moved, text('new'), wanted.transfer);
  const other = await n4a.retrain(file, text('calibration'), { mode: 'transfer', new_model: exact(text('cases')).new_model });
  await predicts(await n4a.load_model(await n4a.export(other, join(place, 'fit.n4a'))), text('new'), wanted.transfer_new_model);
  await predicts(await n4a.retrain(moved, text('train')), text('new'), wanted.retrain_fit);
  assert.deepEqual(await Promise.all(['train', 'calibration'].map((name) => n4a.trained_on(best, text(name)))), [true, false]);
  await assert.rejects(n4a.retrain(best, text('train'), { new_model: {} }), /mode transfer/);
});

test('new rows after the only step, and the columns of another instrument', { skip }, async () => {
  const [step] = await n4a.results(best, 'steps'), { dataset } = JSON.parse(text('train'));
  assert.equal(step.name, 'standard_scale');
  const train = dataset.sources[0].array.values.filter((_, i) => dataset.partitions.values[i] === 'train');
  const { sample_ids: sample_ids, sources } = JSON.parse(text('new')).dataset, X = sources[0].array.values;
  const scaled = X.map((row) => row.map((value, c) => {
    const column = train.map((one) => one[c]), mean = column.reduce((a, b) => a + b, 0) / column.length;
    return (value - mean) / Math.sqrt(column.reduce((sum, one) => sum + (one - mean) ** 2, 0) / column.length);
  }));
  for (const name of [undefined, 'standard_scale', step.node]) {
    const [found] = await n4a.transform(best, X, name, { sample_ids });
    close(found.values, scaled);
    assert.deepEqual(found.sample_ids, sample_ids);
  }
  const cut = await n4a.scoring_targets({ cut_points: [[10, 20]] }, Float64Array.of(5, 10, NaN, 30), [true, true, true, false]);
  assert.deepEqual(cut, { values: [0, 1, null, null], validity_mask: [true, true, false, false], task_type: 'multiclass_classification' });
  const named = { cut_points: [[11], [189]], cut_targets: ['low', 'high'] };
  const mask = { low: [true, false], high: [false, true] };
  const measured = await n4a.scoring_targets(named, { high: [190, 188], low: [10, 12] }, mask);
  assert.deepEqual(measured.values, [[null, 0], [0, null]]);
  assert.equal(await n4a.scoring_targets(await n4a.predict(best, X, { sample_ids }), X.map(() => 1)), null);
  for (const trained of [best, file, text('train')]) assert.deepEqual(await n4a.training_columns(trained, text('wide')), wanted.columns_from_zero);
});

test('intervals follow the calibration', { skip }, async () => {
  const { coverages, group_by: group_by } = wanted.calibrate.options, archive = join(place, 'calibrated.n4a');
  const calibration = await n4a.calibrate(best, text('calibration'), { coverages, group_by });
  for (const [site, radius] of Object.entries(wanted.calibrate.radii)) close(calibration.calibrators[0][site].radii[0].value, radius);
  // The repeated scans of a dataset are one unit.
  const repeated = await n4a.calibrate(best, await n4a.dataset(text('calibration'), undefined, { repetition: 'site' }), { small_sample_policy: 'unbounded' });
  assert.equal(repeated.options.unit, 'site');
  await n4a.calibrate(file, text('calibration'), { coverages, group_by, archive });
  const { site } = JSON.parse(text('new')).dataset.metadata, cells = wanted.intervals.cells.flat();
  for (const [from, model] of [[calibration, best], [archive, archive]]) {
    const { intervals: [first] } = await n4a.predict_calibrated(from, await n4a.predict(model, text('new')), { groups: { site } });
    close(first.lower, cells.map(({ lower }) => lower));
    close(first.upper, cells.map(({ upper }) => upper));
  }
});

test('robustness has the errors after each change of the spectra', { skip }, async () => {
  const { scenarios, outside: { points } } = cases;
  const report = await n4a.robustness(best, text('new'), scenarios, { slice_by: wanted.robustness.options.slice_by });
  close([rmse(report.reference), ...report.scenarios.map(rmse), rmse(report.scenarios[0].slices[0])],
    [wanted.robustness.reference, ...wanted.robustness.scenarios, wanted.robustness.slice]);
  assert.ok((await n4a.robustness_rows(report)).length > 2);
  const changed = await n4a.change_spectra([text('new'), text('calibration')], scenarios[1]);
  changed.forEach((record, i) => close(JSON.parse(record).dataset.sources[0].array.values, wanted.changed[i]));
  const alone = await n4a.robustness_report(text('new'), { points }, [{ points, scenario: scenarios[0] }]);
  close(rmse(alone.reference), wanted.report.reference);
});

test('a run keeps its checkpoint, whatever the number of workers', { skip }, async () => {
  const train = () => n4a.run(exact(text('cases')).recipes.search, text('train'),
    { n_jobs: 2, checkpoint: join(place, 'folds.jsonl'), workspace_path: join(place, 'ws'), save_charts: false });
  await train();
  const again = await train();
  assert.match(again.run.notices.join(' '), /folds\.jsonl/);
  close((await n4a.results(again))[0].rank_score, wanted.top[0].rank_score);
});

test('a recipe gives its variants, and its language its words', { skip }, async () => {
  const { variants } = await n4a.expand_recipe(cases.expand);
  assert.deepEqual(variants.map(({ value }) => value), wanted.expanded);
  assert.equal((await n4a.generate_variants(cases.expand)).length, 2);
  const told = await n4a.expand_recipe([{ model: 'ridge', alpha: { _or_: [1, 2] } }], { changes: true });
  assert.deepEqual([told.first, told.variants[1].changes], [['ridge(alpha=1)'], ['step 1 (ridge): alpha 2, was 1']]);
  const words = (await n4a.get_keyword_registry()).map(({ name }) => name);
  assert.ok(['pipeline', '_or_', 'finetune_params'].every((word) => words.includes(word)));
});

test('each step of a recipe says its number of columns, and too many components are refused', { skip }, async () => {
  const snv = n4a.operator('n4m:preprocessing.scatter.snv'), pls = (n_components) => ({ model: n4a.operator('n4m:models.pls.pls_regression', { n_components }) });
  const exact = (columns) => ({ form: 'exact', columns });
  const { steps, refusal } = await n4a.pipeline_columns([snv, pls(3)], 200000);
  assert.deepEqual(steps.map(({ step, reads, gives }) => [step, reads, gives]), [[1, exact(200000), exact(200000)], [2, exact(200000), { form: 'unknown' }]]);
  for (const width of [2.5, { nir: 2.5 }, 0]) await assert.rejects(n4a.pipeline_columns([snv, pls(3)], width), /is a number of columns/);
  assert.equal(refusal, null);
  const refused = /receives 4 columns, and n_components upper bound is 4; got 50/;
  assert.match((await n4a.pipeline_columns([snv, pls(50)], text('train'))).refusal, refused);
  await assert.rejects(n4a.run([snv, pls(50)], text('train'), { save_artifacts: false }), refused);
});

test('a session keeps its options and its last model', { skip }, async () => {
  const X = Array.from({ length: 24 }, (_, i) => Array.from({ length: 5 }, (_, c) => Math.sin((c * 24 + i + 1) ** 1.5)));
  const y = X.map((row) => 2 * row[0] - row[1] + 0.5 * row[2]), model = n4a.operator('n4m:models.regularized.ridge', { alpha: 0.1 });
  const session = n4a.session([n4a.operator('n4m:preprocessing.scaling.standard_scale'), { model }], { ...quiet, random_state: 3 });
  await assert.rejects(n4a.predict(session, X), /no model yet/);
  await session.run({ X, y });
  const found = await n4a.predict(session, X.slice(0, 3)), saved = await n4a.load_session(await n4a.export(session, join(place, 'session.n4a')));
  close(found.y_pred, y.slice(0, 3), 0.1);
  assert.deepEqual((await n4a.predict(saved, X.slice(0, 3))).y_pred, found.y_pred);
  await assert.rejects(session.run({ X, y }, { njobs: 2 }), /n_jobs/);
  await assert.rejects(session.run({ X, y, sample_ids: X.map(() => 'a') }), /'a' is on several rows/);
  await assert.rejects(n4a.predict(session, X.map((row) => row.slice(1))), /4/);
  const seen = [];
  await session.run({ X, y }, { progress: (task) => seen.push(task) });
  assert.ok(seen.length && seen.at(-1).folds_done <= seen.at(-1).folds_total);
  await assert.rejects(session.run({ X, y }, { progress: () => { throw new Error('enough'); } }), /enough/);
  const counts = [], tuning = { n_trials: 6, metric: 'rmse', space: { 'ridge.alpha': { type: 'float', low: 0.01, high: 10, log: true } },
    progress_callback: ({ checkpoint }) => { counts.push(checkpoint.trials.length); return counts.length < 2; } };
  await assert.rejects(n4a.run([{ split: 'kfold', params: { n_splits: 3 } }, { model, name: 'ridge' }], { X, y }, { ...quiet, random_state: 3, tuning }), /cancelled/);
  assert.equal(counts.length, 2);
});

test('diagnostics accepts typed arrays and label strings', { skip }, async () => {
  const scores = await n4a.diagnostics({
    task: 'classification', truth: ['a', 'b'], predicted: Float64Array.of(.5, .5), prediction_kind: 'probabilities',
  });
  assert.equal(typeof scores.roc_auc, 'number');
});

test('full retraining keeps the predictions and scores by sample', { skip }, async () => {
  const y = Array.from({ length: 16 }, (_, i) => Math.floor(i / 2));
  const data = await n4a.dataset(y.map((_, i) => [i, i + 1]), y, {
    metadata: { leaf: y.map(String) }, repetition: 'leaf', aggregate: 'leaf',
  });
  const run = await n4a.run([{ model: 'n4m:models.regularized.ridge' }], data, { ...quiet, random_state: 7 });
  const again = await n4a.retrain(run, data, { random_state: 7 });
  const read = async (result) => (await n4a.results(result, 'query')).map(({ partition, fold_id, scores, y_pred }) => [partition, fold_id, scores, y_pred]);
  const first = await read(run);
  const options = { partition: 'train', scope: 'refit' };
  const [stored] = await n4a.results(run, 'top', { ...options, aggregated: true });
  assert.equal(stored.y_pred.length, 8);
  for (const by_repetition of [true, 'leaf']) {
    const [joined] = await n4a.results(run, 'top', { ...options, by_repetition });
    close(joined.rank_score, stored.rank_score);
    close(joined.y_pred, stored.y_pred);
  }
  assert.deepEqual(await read(again), first);
});

test('scoring keeps vectors and refuses unequal target or mask lengths', { skip }, async () => {
  const cut = await n4a.scoring_targets({ cut_points: [[11]] }, [null, 10, 12]);
  assert.deepEqual(cut.values, [null, 0, 1]);
  assert.deepEqual(cut.validity_mask, [false, true, true]);
  const prediction = { cut_points: [[11], [189]], cut_targets: ['low', 'high'] };
  const values = { low: [10, 12], high: [190, 188] };
  await assert.rejects(n4a.scoring_targets(prediction, { ...values, high: [190] }), /2.*1/);
  await assert.rejects(n4a.scoring_targets(prediction, values, { high: [true], low: [true, false] }), /1.*2/);
});
