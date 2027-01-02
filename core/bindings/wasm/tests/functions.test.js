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
const values = async (model, data, options) => (await n4a.predict(model, data, options)).predicted;
const predicts = async (model, data, expected) => close(Array.from(await values(model, data)), expected);

let place, runs, second, best, file;
before(async () => {
  if (skip) return;
  place = mkdtempSync(join(tmpdir(), 'n4a-test-'));
  const { search, failing } = exact(text('cases')).recipes;
  runs = await n4a.run([search, failing], text('train'), quiet);
  second = await runs.models.sort().get(1);
  best = runs.best;
  file = await n4a.export(best, join(place, 'model.n4a'));
});
after(() => place && rmSync(place, { recursive: true }));

test('several recipes give one table, with the failures and the notices', { skip }, async () => {
  assert.ok((await runs.failures).columns.message.some((message) => message.includes(wanted.failed[0].error)));
  assert.deepEqual(runs.notices, wanted.notices);
  for (const warning of wanted.warnings) assert.ok(runs.warnings.includes(warning));
  const ranked = runs.models.sort(), { columns } = await ranked.table(['id', 'name', 'cv.rmse']);
  close(Array.from(columns['cv.rmse']), wanted.top.map(({ rank_score }) => rank_score));
  assert.deepEqual((await ranked.provenance()).columns.variant, wanted.top.map(({ variant_id }) => variant_id));
  for (const [i, top] of wanted.top.entries()) {
    const model = await ranked.get(i), { method_id, ...params } = top.params;
    assert.deepEqual([model.name, model.params], [top.model_name, params]);
    assert.match(model.operator, new RegExp(method_id.replaceAll('.', '\\.')));
    const held = model.predictions('cv');
    assert.equal((await held.predicted).length, (await held.sample_ids).length);
  }
  assert.equal(best.id, columns.id[0]);
  assert.ok((await runs.models.report()).rows);
  const compared = await runs.models.compare(best.id);
  assert.equal(compared.rows, 1);
  close(compared.columns.difference[0], wanted.top[1].rank_score - wanted.top[0].rank_score);
  assert.ok((await runs.models.summary('name')).columns.n[0] > 1);
  assert.equal(runs.models.worst, undefined);
});

test('each model predicts, also from its file', { skip }, async () => {
  assert.equal(runs.random_state, wanted.seed);
  for (const source of [second, await second.export(), await n4a.export(second, join(place, 'second.n4a'))]) await predicts(source, text('new'), wanted.predict.second);
  await assert.rejects(best.predict(text('new'), { predictor: 'fold0' }), /keep_models/);
  for (const model of [runs, best, file, await n4a.export(best), await n4a.load_model(file), await n4a.load_session(file)]) await predicts(model, text('new'), wanted.predict.best);
  for (const model of [best, file]) close((await n4a.explain(model, text('new'), { method: 'linear' })).attributions, wanted.explain);
  assert.ok((await n4a.inspect_n4a(file)) && (await n4a.inspect_n4a(await best.export())));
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
  const [step] = best.steps, { dataset } = JSON.parse(text('train'));
  assert.equal(step.name, 'standard_scale');
  const train = dataset.sources[0].array.values.filter((_, i) => dataset.partitions.values[i] === 'train');
  const { sample_ids: sample_ids, sources } = JSON.parse(text('new')).dataset, X = sources[0].array.values;
  const scaled = X.map((row) => row.map((value, c) => {
    const column = train.map((one) => one[c]), mean = column.reduce((a, b) => a + b, 0) / column.length;
    return (value - mean) / Math.sqrt(column.reduce((sum, one) => sum + (one - mean) ** 2, 0) / column.length);
  }));
  const [{ node }] = await best.transform(X, 'standard_scale', sample_ids);
  for (const name of [undefined, 'standard_scale', node]) {
    const [found] = await n4a.transform(best, X, name, { sample_ids });
    close(found.values, scaled);
    assert.deepEqual(found.sample_ids, sample_ids);
  }
  // The bands of a matrix.
  const [{ array, axis_coordinates: { wavelength } }] = JSON.parse(text('wide')).dataset.sources;
  const turned = await n4a.dataset({ nir: array.values }, undefined, { wavelengths: wavelength, unit: 'nm' });
  assert.deepEqual(await n4a.training_columns(best, turned), wanted.columns_from_zero);
  for (const trained of [best, file, text('train')]) assert.deepEqual(await n4a.training_columns(trained, text('wide')), wanted.columns_from_zero);
});

test('a model that cuts its target cuts the measured values too', { skip }, async () => {
  // Points at 10 and 20: a value on a point goes up, and a missing one stays missing.
  const X = Array.from({ length: 9 }, (_, i) => [i, i * i]), y = X.map((_, i) => [5, 15, 30][i % 3] + i / 10);
  const cut = { y_processing: n4a.operator('n4m:preprocessing.resampling.range_discretizer', { edges: [10, 20] }) };
  const nearest = { model: n4a.operator('ml-knn', { k: 1 }), allow_training_rows_in_artifact: true };
  const run = await n4a.run([cut, nearest], { X, y }, quiet), found = await run.predict(X.slice(0, 4));
  // The nearest row is the row itself.
  const classes = await found.predicted, [low, middle, high] = classes;
  const measured = await found.with_measured(Float64Array.of(5, 10, NaN, 30));
  assert.deepEqual(await measured.measured, [low, middle, null, high]);
  close(await measured.score('accuracy'), 2 / 3);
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
  assert.deepEqual((await (await n4a.predict(best, text('new'))).metadata).site, site);
  for (const [from, model] of [[calibration, best], [archive, archive]]) {
    const { columns } = await (await n4a.predict_calibrated(from, await n4a.predict(model, text('new')))).intervals;
    close(Array.from(columns.lower), cells.map(({ lower }) => lower));
    close(Array.from(columns.upper), cells.map(({ upper }) => upper));
  }
});

test('robustness has the errors after each change of the spectra', { skip }, async () => {
  const { scenarios, outside: { points } } = cases;
  const report = await n4a.robustness(best, text('new'), scenarios, { slice_by: wanted.robustness.options.slice_by });
  close([rmse(report.reference), ...report.scenarios.map(rmse), rmse(report.scenarios[0].slices[0])],
    [wanted.robustness.reference, ...wanted.robustness.scenarios, wanted.robustness.slice]);
  assert.ok((await n4a.robustness_rows(report)).length > 2);
  const changed = await n4a.change_spectra([text('new'), text('calibration')], scenarios[1]);
  changed.forEach((data, i) => close(data.toJSON().dataset.sources[0].array.values, wanted.changed[i]));
  const alone = await n4a.robustness_report(text('new'), { points }, [{ points, scenario: scenarios[0] }]);
  close(rmse(alone.reference), wanted.report.reference);
});

test('a run keeps its checkpoint, whatever the number of workers', { skip }, async () => {
  const train = () => n4a.run(exact(text('cases')).recipes.search, text('train'),
    { n_jobs: 2, checkpoint: join(place, 'folds.jsonl'), workspace_path: join(place, 'ws'), save_charts: false });
  await train();
  const again = await train();
  assert.match(again.notices.join(' '), /folds\.jsonl/);
  close(await again.best.score(), wanted.top[0].rank_score);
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
  const found = Array.from(await values(session, X.slice(0, 3))), saved = await n4a.load_session(await n4a.export(session, join(place, 'session.n4a')));
  close(found, y.slice(0, 3), 0.1);
  assert.deepEqual(Array.from(await values(saved, X.slice(0, 3))), found);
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

test('two arrays have their scores, from typed arrays and from texts', { skip }, async () => {
  const numbers = await n4a.predictions(Float32Array.of(1, 2, 4), { measured: Float64Array.of(1, 2, 3) });
  close(await numbers.score('rmse'), Math.sqrt(1 / 3));
  const even = await n4a.predictions(null, { measured: ['a', 'b'], probabilities: [Float64Array.of(.5, .5), Float64Array.of(.5, .5)], classes: ['a', 'b'] });
  const scores = Object.fromEntries([...await even.scores()].map(({ metric, value }) => [metric, value]));
  assert.equal(scores.roc_auc, 0.5);
});

test('full retraining keeps the predictions and scores by sample', { skip }, async () => {
  const y = Array.from({ length: 16 }, (_, i) => Math.floor(i / 2));
  const data = await n4a.dataset(y.map((_, i) => [i, i + 1]), y, {
    metadata: { leaf: y.map(String) }, repetition: 'leaf', aggregate: 'leaf',
  });
  const run = await n4a.run([{ model: 'n4m:models.regularized.ridge' }], data, { ...quiet, random_state: 7 });
  const again = await n4a.retrain(run, data, { random_state: 7 });
  // The leaves with one name are one sample.
  assert.equal(await run.best.predictions('cv').length, 8);
  const scores = async ({ models }) => { const { columns: { model, ...others } } = await models.scores('fold'); return others; };
  assert.deepEqual(await scores(again), await scores(run));
  for (const partition of ['cv', 'train']) assert.deepEqual(await again.best.predictions(partition).predicted, await run.best.predictions(partition).predicted);
  // Each leaf has the mean of its two scans.
  const scans = run.best.score_on('scan').predictions('cv'), [names, found] = await Promise.all([scans.sample_ids, scans.predicted]);
  assert.equal(names.length, 16);
  const means = Object.fromEntries([...new Set(names)].map((leaf) => [leaf, names.reduce((sum, name, row) => sum + (name === leaf ? found[row] / 2 : 0), 0)]));
  const expected = Math.sqrt(Object.entries(means).reduce((sum, [leaf, mean]) => sum + (mean - Number(leaf)) ** 2, 0) / 8);
  for (const model of [run.best.score_on({ unit: 'sample' }), run.best.average_scans(), run.best.average_scans('leaf')]) {
    const joined = model.predictions('cv');
    close(Array.from(await joined.predicted), (await joined.sample_ids).map((leaf) => means[leaf]));
    close(Array.from(await joined.n_scans), Array(8).fill(2));
    close(await model.score('cv.rmse'), expected);
  }
});

test('measured values of several targets keep their names and their missing ones', { skip }, async () => {
  const found = await n4a.predictions([[1, 10], [2, 20]], { sample_ids: ['a', 'b'], targets: ['low', 'high'] });
  const residuals = await (await found.with_measured({ high: [11, NaN], low: [null, 2] })).residuals;
  assert.deepEqual([Array.from(residuals.low), Array.from(residuals.high)], [[NaN, 0], [-1, NaN]]);
  // The names say which column is which, in any order.
  const turned = await n4a.predictions({ high: [10, 20], low: [1, 2] }, { targets: ['low', 'high'], measured: { low: [1, 2], high: [10, 20] } });
  assert.deepEqual((await turned.table()).columns['predicted.low'], Float64Array.of(1, 2));
  assert.equal(await turned.score('rmse'), 0);
  await assert.rejects(found.with_measured({ low: [10, 12], wet: [1, 2] }), /wet/);
  await assert.rejects(found.with_measured({ low: [10, 12], high: [190] }));
});
