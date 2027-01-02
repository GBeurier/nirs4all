// Results, models and predictions on one small dataset whose scores are known by hand. Each model gives one column of the
// spectra as it is. The errors of `first` are 1 and -1 in cross-validation, then 3 and 4 on the two test rows. Those of
// `second` are 2, then 0 and 1.
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test, { after } from 'node:test';
import { fileURLToPath } from 'node:url';
import * as n4a from '../src/index.js';

const skip = !process.env.NIRS4ALL_CORE_CLI && 'needs NIRS4ALL_CORE_CLI, the program of Core';
const methods = await import('@nirs4all/methods').catch(() => null);
const file = fileURLToPath(new URL('./controllers/models.mjs', import.meta.url));
const place = mkdtempSync(join(tmpdir(), 'n4a-objects-'));
after(() => rmSync(place, { recursive: true }));

const y = [1, 2, 3, 4, 5, 6, 7, 8], ids = [...'abcdefgh'], rootOf = Math.sqrt;
const errors = [[1, -1, 1, -1, 1, -1, 3, 4], [2, 2, 2, 2, 2, 2, 0, 1]];
const X = y.map((value, row) => errors.map((each) => value + each[row]));
const site = ids.map((_, row) => ['north', 'south'][row % 2]);
const folds = [0, 2, 4].map((at, k) => ({ fold_id: `f${k + 1}`, train_sample_ids: ids.slice(0, 6).filter((_, row) => row < at || row > at + 1), validation_sample_ids: ids.slice(at, at + 2) }));
const partition = ids.map((_, row) => (row < 6 ? 'train' : 'test'));
const data = { X, y, sample_ids: ids, metadata: { site }, partition, folds, name: 'corn' };
const column = (index) => n4a.operator(`${file}#column`, { index });
const two_models = [{ _or_: [{ model: column(0), name: 'first' }, { model: column(1), name: 'second' }] }];
const quiet = { save_artifacts: false, random_state: 1 };
const largest = (measured, predicted) => Math.max(...measured.map((value, row) => Math.abs(value - predicted[row])));
const shift = (measured, predicted) => measured.reduce((sum, value, row) => sum + predicted[row] - value, 0) / measured.length;

const close = (found, expected) => {
  const [a, b] = [found, expected].map((values) => (typeof values === 'number' ? [values] : Array.from(values)));
  assert.equal(a.length, b.length);
  a.forEach((value, i) => assert.ok(Math.abs(value - b[i]) < 1e-12, `${value} is not ${b[i]}`));
};
const named = async (models) => { const found = []; for await (const { name } of models) found.push(name); return found; };
const text = (bytes) => new TextDecoder().decode(bytes);

/** The same test with the program of Core and with WebAssembly, each one on its own run. */
function both(title, check) {
  for (const [where, missing, settings] of [['Node.js', skip, false], ['page', !methods && 'needs @nirs4all/methods', { methods }]])
    test(`${where}: ${title}`, { skip: missing }, async () => {
      n4a.use_wasm(settings);
      try { await check(await n4a.run(two_models, data, quiet), where === 'page'); } finally { n4a.use_wasm(false); }
    });
}

both('the results give the chosen model, its scores and the tables', async (result) => {
  const { best } = result;
  assert.deepEqual([best.name, best.chosen, best.refitted, best.dataset, best.params.index], ['first', true, true, 'corn', 0]);
  close(await best.score(), 1);
  close(await best.score('cv.rmse'), 1);
  close(await best.score('rmse', 'test'), rootOf(12.5));
  // The sum of squares around 3.5 is 17.5, and the errors make 6.
  close(await best.score('cv.r2'), 1 - 6 / 17.5);
  close(await best.score_on('scan').score('test.rmse'), rootOf(12.5));
  assert.equal(result.random_state, 1);
  assert.equal((await result.runs).rows, 1);
  assert.deepEqual((await result.datasets).columns.best_name, ['first']);
  assert.equal((await result.failures).rows, 0);
  assert.equal((await result.fold_samples).columns.fold.includes('f2'), true);
  assert.equal((await result.validate()).valid, true);
  for (const told of [result, best, result.models]) assert.match(await told.text(), /first/);
  const { scores, partitions } = await best.report();
  assert.ok(scores.rows && partitions.rows);
});

both('a selection of models filters, sorts and keeps the first ones', async ({ models, best }, page) => {
  assert.equal(await models.length, 2);
  const ranked = await models.sort('test_average.rmse').table(['name', 'test_average.rmse']);
  assert.deepEqual(ranked.columns.name, ['second', 'first']);
  close(ranked.columns['test_average.rmse'], [rootOf(0.5), rootOf(12.5)]);
  assert.deepEqual([...ranked].map((row) => row.name), ranked.columns.name);
  assert.deepEqual(await named(models.top(1)), ['first']);
  assert.deepEqual(await named(models.top(1, { by: 'test_average.rmse' })), ['second']);
  // The run refits only the model that it chose: the other one has no `test.rmse`, and the notes say why.
  const refitted = await models.sort('test.rmse').table(['name', 'test.rmse']);
  assert.deepEqual(refitted.columns.name, ['first']);
  close(refitted.columns['test.rmse'], [rootOf(12.5)]);
  assert.match(refitted.notes.join(' '), /`second`.*did not refit.*`test_average\.rmse`/);
  assert.ok(Number.isNaN(await (await models.filter({ name: 'second' }).get(0)).score('test.rmse')));
  assert.deepEqual(await named(models.sort('cv.rmse')), ['first', 'second']);
  assert.deepEqual(await named(models.filter({ params: { index: { min: 1 } } })), ['second']);
  const second = models.filter({ name: 'sec*' });
  assert.equal(await second.length, 1);
  assert.equal((await models.get((await second.get(0)).id)).name, 'second');
  // Every pair of rows has the same error.
  const by_fold = [...await second.scores('fold')].filter((row) => row.metric === 'rmse' && row.partition === 'cv' && row.fold !== null);
  close(by_fold.map(({ value }) => value), [2, 2, 2]);
  for (const name of ['operator', 'language', 'library', 'version', 'program']) assert.ok(name in (await models.provenance()).columns, name);
  assert.equal((await models.folds()).rows, 6);
  assert.equal((await models.summary('name')).rows, 2);
  const { columns: compared } = await models.compare(best.id, 'cv.rmse');
  close(compared.score_model, [2]);
  close(compared.score_reference, [1]);
  await assert.rejects(models.filter({ colour: 'red' }).table(), /colour/);
  assert.throws(() => models.top(1, { groups: 2 }), /groups/);
  const made = await models.save(page ? 'table.csv' : join(place, 'table.csv'), { columns: ['name', 'cv.rmse'] });
  assert.match(page ? text(made) : readFileSync(made, 'utf8'), /second/);
});

both('predictions have their rows, and a question on some of them', async ({ best, models }, page) => {
  const tested = best.predictions('test');
  assert.equal(await tested.length, 2);
  assert.deepEqual(await tested.sample_ids, ['g', 'h']);
  for (const [name, values] of Object.entries({ measured: [7, 8], predicted: [10, 12], residuals: [3, 4], positions: [6, 7] })) close(await tested[name], values);
  assert.deepEqual((await tested.metadata).site, ['north', 'south']);
  assert.deepEqual([await tested.model, await tested.partition], [best.id, 'test']);
  close(await tested.filter({ sample_ids: 'h' }).score('rmse'), 4);
  close(await tested.filter({ metadata: { site: 'north' } }).score('rmse'), 3);
  assert.throws(() => tested.filter({ sample_ids: 'h' }).filter({ sample_ids: 'g' }), /one filter/);
  close(await models.predictions('test', 'average').filter({ sample_ids: 'g' }).predicted, [10, 7]);
  assert.equal((await models.predictions('test', 'average').table('wide')).rows, 2);
  // Without a refit there is no prediction of the test rows, and the folds do not take its place in silence.
  const of_refits = await models.predictions('test').table();
  close(of_refits.columns.predicted, [10, 12]);
  assert.match(of_refits.notes.join(' '), /did not refit this model/);
  await assert.rejects((await models.filter({ name: 'second' }).get(0)).predictions('test').predicted, /did not refit this model.*`average`/);
  assert.deepEqual(await best.predictions('cv', 'f2').sample_ids, ['c', 'd']);
  assert.deepEqual(new Set((await best.predictions('cv', 'average').table()).columns.predictor), new Set(['average']));
  const made = await tested.save(page ? 'rows.csv' : join(place, 'rows.csv'));
  assert.equal((page ? text(made) : readFileSync(made, 'utf8')).trim().split('\n').length, 3);
  assert.ok((await tested.chart('measured_predicted')).panels.length);
  assert.match(await best.chart('residuals', { format: 'svg' }), /^<svg/);
  await assert.rejects(models.chart('no_such_chart'), /no_such_chart/);
});

both('a metric of the user is a function or an object, after the run and in its choice', async ({ best }) => {
  close(await best.score(largest, 'test'), 4);
  close(await best.score({ score: largest }, 'test'), 4);
  close(await best.predictions('test').score(largest), 4);
  await assert.rejects(best.score(() => { throw new Error('no water in the tank'); }, 'test'), /no water in the tank/);
  // The mean errors are 0 and 2: this metric chooses the other model.
  for (const metric of [shift, { score: shift }]) {
    const chosen = (await n4a.run(two_models, data, { ...quiet, selection: { metric, direction: 'maximize' } })).best;
    assert.equal(chosen.name, 'second');
    close(await chosen.score(), 2);
  }
});

both('the predictions and the scores of another program stand beside the models', async (result) => {
  const other = await n4a.predictions(y.slice(0, 6).map((value) => value + 0.5), { sample_ids: ids.slice(0, 6) });
  const all = await result.add(other, 'laboratory', { partition: 'cv' });
  assert.equal(await all.models.length, 3);
  const first = await all.models.sort('cv.rmse').get(0);
  assert.equal(first.name, 'laboratory');
  close(await first.score('cv.rmse'), 0.5);
  const published = await result.add(null, { name: 'published', scores: { 'test.rmse': 0.31 } });
  close(await (await published.models.filter({ name: 'published' }).get(0)).score('test.rmse'), 0.31);
  // The first results stay as they were.
  assert.equal(await result.models.length, 2);
  // The other program has the best score, and no part in the choice of the run.
  assert.equal(all.best.id, result.best.id);
});

both('the predictions of a run become those of another program', async (result) => {
  const all = await result.add(result.best.predictions('test'), 'copy');
  close(await (await all.models.filter({ name: 'copy' }).get(0)).score('test.rmse'), rootOf(12.5));
  const again = await result.best.predictions('test').with_measured({ h: 11, g: 10 });
  close(await again.residuals, [0, 1]);
});

both('results are joined, and stay after the first ones are closed', async (result) => {
  const alone = await n4a.run([{ model: column(1), name: 'alone' }], data, quiet), joined = await alone.join([result]);
  alone.close();
  assert.equal((await joined.runs).rows, 2);
  assert.equal(await joined.models.length, 3);
  assert.equal((await joined.datasets).rows, 1);
  close(await (await joined.models.top(1, 'test.rmse').get(0)).score('test.rmse'), rootOf(0.5));
  close(await (await (await joined.models.filter({ name: 'alone' }).get(0)).predict(X)).predicted, X.map((row) => row[1]));
});

both('the file of a model holds what the user chose', async (result) => {
  const files = [await result.best.export(), await result.export(undefined, 'results'), await n4a.export(result.best, undefined, { contents: ['model', 'scores'] })];
  for (const bytes of files) {
    const model = await n4a.load_model(bytes);
    close(await (await model.predict(X)).predicted, X.map((row) => row[0]));
  }
  // Only the second file has the samples of the laboratory.
  const open = (bytes) => n4a.open_results(bytes);
  close(await (await open(files[0])).best.score('test.rmse'), rootOf(12.5));
  assert.deepEqual(await (await open(files[1])).best.predictions('test').sample_ids, ['g', 'h']);
  await assert.rejects(async () => (await open(files[0])).best.predictions('test').sample_ids);
  const scored = await result.predict({ X, y, sample_ids: ids.map((name) => `new ${name}`) });
  close(await scored.score('rmse'), rootOf((6 + 25) / 8));
});

both('a loaded model knows its name and its scores', async (result) => {
  const model = await n4a.load_model(await result.export());
  assert.equal(model.name, 'first');
  close(await model.score('test.rmse'), rootOf(12.5));
});

both('a model without a refit says it, and a refitted one predicts', async (result) => {
  await assert.rejects((await result.models.filter({ name: 'second' }).get(0)).predict(X), /second/);
  const refitted = await n4a.run(two_models, data, { ...quiet, refit: { top_k: 2 } });
  close(await (await (await refitted.models.filter({ name: 'second' }).get(0)).predict(X)).predicted, X.map((row) => row[1]));
});

both('the models of the folds predict, and a fitted model is written alone', async () => {
  const run = await n4a.run([{ model: n4a.operator(`${file}#level`) }], data, { ...quiet, keep_models: 'all' }), rows = X.slice(0, 2);
  // The fold f1 learns from 3, 4, 5 and 6.
  close(await (await run.predict(rows)).predicted, [3.5, 3.5]);
  close(await (await run.predict(rows, { predictor: 'f1' })).predicted, [4.5, 4.5]);
  close(await (await n4a.predict(run.best, rows, { predictor: 'average' })).predicted, [3.5, 3.5]);
  assert.equal(JSON.parse(text(await run.export_model())).state, 3.5);
  assert.equal(JSON.parse(text(await run.best.export_model(undefined, 'f1'))).state, 4.5);
});

both('one model is trained again alone, and a chart of a dataset shows the rows that its run left out', async (result) => {
  const again = await result.best.retrain(data, { mode: 'model' });
  assert.deepEqual(await named(again.models), ['first']);
  close(await again.best.score(), 1);
  const rows = { ...data, folds: undefined, metadata: { dry: ids.map((id) => id !== 'b') } };
  const results = await n4a.run([{ exclude: n4a.operator(`${file}#dry`) }, { model: column(0) }], rows, quiet);
  assert.match((await n4a.chart('exclusion_chart', { dataset: rows, results })).panels[0].title, /^1 of 6 rows removed/);
  await assert.rejects(n4a.chart('exclusion_chart', { dataset: data }), /the result of a run/);
});

both('each of several targets has its scores', async () => {
  const run = await n4a.run([{ model: n4a.operator(`${file}#same`) }], { ...data, y: { protein: y, oil: y }, metadata: undefined }, quiet);
  close(await run.best.score_on({ target: 'protein' }).score('cv.rmse'), 1);
  close(await run.best.score_on({ target: 'oil' }).score('cv.rmse'), 2);
  const tested = run.best.predictions('test'), { protein, oil } = await tested.residuals;
  assert.deepEqual((await tested.targets).map(({ name }) => name), ['protein', 'oil']);
  close(protein, [3, 4]);
  close(oil, [0, 1]);
  close(await tested.score((measured, predicted) => largest([...measured.flatMap((row) => [...row])], predicted.flatMap((row) => [...row]))), 4);
});

both('given predictions have their scores, and measured values can come later', async () => {
  const sample_ids = ['a', 'b', 'c'], given = await n4a.predictions([2, 3, 5], { sample_ids, measured: [1, 3, 3], name: 'laboratory' });
  close(await given.score('rmse'), rootOf(5 / 3));
  close(await given.score('mae'), 1);
  close(await given.residuals, [1, 0, 2]);
  close([...await given.scores()].find(({ metric }) => metric === 'mae').value, 1);
  assert.match(await given.text(), /laboratory/);
  const later = await n4a.predictions([2, 3, 5], { sample_ids });
  assert.equal(await later.residuals, undefined);
  for (const values of [{ c: 3, a: 1, b: 3 }, new Map([['b', 3], ['c', 3], ['a', 1]]), [1, 3, 3]]) close(await (await later.with_measured(values)).residuals, [1, 0, 2]);
  close(await (await later.with_measured([1, NaN, 3])).score('rmse'), rootOf(5 / 2));
  await assert.rejects(later.with_measured([1, 2]));
});

both('classes are texts, and probabilities have a column for each', async () => {
  const measured = ['ripe', 'green', 'ripe', 'ripe'], given = await n4a.predictions(['ripe', 'green', 'green', 'ripe'], { measured });
  close(await given.score('accuracy'), 3 / 4);
  // Two of the three ripe ones, and the green one.
  close(await given.score('balanced_accuracy'), (2 / 3 + 1) / 2);
  assert.deepEqual(await given.predicted, ['ripe', 'green', 'green', 'ripe']);
  close(await given.score((seen, found) => seen.filter((value, row) => value !== found[row]).length), 1);
  // A class is a number, and its name is beside it.
  close(await given.score((seen, found, params, { class_names: [names] }) => seen.filter((value) => names[value] === 'ripe').length), 3);
  const probabilities = [[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.7, 0.3]], likely = await n4a.predictions(null, { measured, probabilities, classes: ['ripe', 'green'] });
  assert.deepEqual(await likely.predicted, ['ripe', 'green', 'green', 'ripe']);
  close((await likely.probabilities).green, [0.1, 0.8, 0.6, 0.3]);
  // Every ripe one has a higher probability than the green one.
  close(await likely.score('roc_auc'), 1);
  const even = await n4a.predictions(null, { measured: ['a', 'b'], probabilities: [[0.5, 0.5], [0.5, 0.5]], classes: ['a', 'b'] });
  close(await even.score('roc_auc'), 0.5);
});

both('the scans of a sample are averaged before the scores', async () => {
  const scans = await n4a.predictions([1, 3, 10, 12], { sample_ids: ['a', 'a', 'b', 'b'], measured: [2, 2, 10, 10] }), averaged = scans.average_scans();
  assert.deepEqual(await averaged.sample_ids, ['a', 'b']);
  close(await averaged.predicted, [2, 11]);
  close(await averaged.n_scans, [2, 2]);
  close(await averaged.score('rmse'), rootOf(1 / 2));
});

both('several targets have their names', async () => {
  await assert.rejects(n4a.predictions([[1, 2], [3, 4]], { targets: ['oil'] }), /1 names for the 2 columns/);
  const found = await n4a.predictions([[1, 30], [2, 40]], { targets: ['oil', 'ash'], measured: { ash: [29, 41], oil: [1, 2] } });
  const { oil, ash } = await found.residuals;
  close(oil, [0, 0]);
  close(ash, [1, -1]);
});

test('Node.js: results are saved in a folder, a file or a page, and opened', { skip }, async () => {
  const result = await n4a.run(two_models, data, quiet);
  for (const path of [join(place, 'corn'), join(place, 'corn.zip')]) {
    assert.equal(await result.save(path), path);
    const opened = await n4a.open_results(path);
    close(await opened.best.score('test.rmse'), rootOf(12.5));
    close(await (await opened.predict(X)).predicted, X.map((row) => row[0]));
  }
  assert.match(readFileSync(await result.save(join(place, 'corn.html')), 'utf8'), /^<!doctype html/i);
  const picture = await result.models.chart('measured_predicted', join(place, 'chart.svg'));
  assert.ok(existsSync(picture));
  await assert.rejects(n4a.open_results(join(place, 'nowhere')));
});

test('page: the files of results are bytes, which Node.js reads too', { skip: !methods && 'needs @nirs4all/methods' }, async () => {
  n4a.use_wasm({ methods });
  try {
    const result = await n4a.run(two_models, data, quiet), files = await result.save(), opened = await n4a.open_results(files);
    close(await opened.best.score('test.rmse'), rootOf(12.5));
    close(await (await opened.predict(X)).predicted, X.map((row) => row[0]));
    assert.match(text(await result.save('corn.html')), /^<!doctype html/i);
    await assert.rejects(result.save('corn.zip'), /zip/);
    await assert.rejects(result.save('corn'), /Node\.js/);
  } finally { n4a.use_wasm(false); }
});
