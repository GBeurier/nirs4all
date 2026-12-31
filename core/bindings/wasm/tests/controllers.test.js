// Models of JavaScript in a recipe: several targets, weights, classes, seeds, a search and a file.
import assert from 'node:assert/strict';
import { copyFile, mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import * as n4a from '../src/index.js';
import { half, line, unitRange } from './controllers/models.mjs';

const skip = !process.env.NIRS4ALL_CORE_CLI && 'needs NIRS4ALL_CORE_CLI, the program of Core';
const file = fileURLToPath(new URL('./controllers/models.mjs', import.meta.url));
const named = (name, params) => n4a.operator(`${file}#${name}`, params);
const quiet = { save_artifacts: false };

const methods = await import('@nirs4all/methods').catch(() => null);
function both(title, check) {
  test(title, { skip }, check);
  test(`page: ${title}`, { skip: !methods && 'needs @nirs4all/methods' }, async () => {
    n4a.use_wasm({ methods });
    try { await check(); } finally { n4a.use_wasm(false); }
  });
}

let state = 5;
const X = Array.from({ length: 20 }, () => Array.from({ length: 4 }, () => (state = state * 16807 % 2147483647) / 2147483647));
const y = X.map((row) => 3 * row[0] - row[1]), middle = [...y].sort((a, b) => a - b)[10];
const classes = y.map((value) => (value >= middle ? 'high' : 'low'));
X.forEach((row, i) => { if (y[i] >= middle) row.forEach((_, c) => { row[c] += 1; }); });
const folds = { split: { class: 'n4m:splitters.spxy_fold', params: { n_splits: 3 } } };
const table = (rows) => ({ rows: rows.length, cols: rows[0].length, values: rows.flat() });
const direct = (rows, targets, alpha = 1, fresh = X) => line.predict(line.fit(table(rows), table(targets.map((v) => [v])), { alpha }, {}), table(fresh));
const close = (found, expected) => {
  const [a, b] = [found, expected].map((values) => values.flat());
  assert.equal(a.length, b.length);
  a.forEach((value, i) => assert.ok(Math.abs(value - b[i]) < 1e-9, `${value} is not ${b[i]}`));
};

test('a model gives the same numbers in a recipe, after a file, and alone', { skip }, async () => {
  const two = y.map((value) => [value, 2 - value]), folder = await mkdtemp(join(tmpdir(), 'n4a-test-'));
  try {
    const made = await n4a.run([named('unitRange'), named('half'), folds, { model: named('line') }], { X, y: two }, { ...quiet, random_state: 1 });
    const scaled = table(half.transform(null, table(unitRange.transform(unitRange.fit(table(X)), table(X)))));
    const expected = line.predict(line.fit(scaled, table(two), { alpha: 1 }, {}), scaled);
    for (const model of [made, await n4a.export(made, join(folder, 'model.n4a'))]) close((await n4a.predict(model, X)).y_pred, expected);
    assert.match(Object.values(made.run.operators)[0].version, /^Node\.js /);
  } finally { await rm(folder, { recursive: true }); }
});

both('weights go to the fit', async () => {
  const values = Object.fromEntries(X.map((_, i) => [`s${i}`, i < 10 ? 1 : 10])), model = named('line', { alpha: 0.1 });
  const weighted = await n4a.run([folds, { model, fit_inputs: { sample_weight: { values } } }], { X, y }, { ...quiet, random_state: 1 });
  const state = line.fit(table(X), table(y.map((v) => [v])), model.params, { weights: Object.values(values) });
  close((await n4a.predict(weighted, X)).y_pred, line.predict(state, table(X)));
});

both('absolute module paths keep spaces and literal percent escapes', async () => {
  const folder = await mkdtemp(join(tmpdir(), 'n4a-model-'));
  try {
    const module = join(folder, 'my%20model copy.mjs');
    await copyFile(file, module);
    const model = n4a.operator(`${module}#line`);
    const run = await n4a.run([folds, { model }], { X, y }, quiet);
    close((await n4a.predict(run, X)).y_pred, direct(X, y));
  } finally { await rm(folder, { recursive: true, force: true }); }
});

both('a classifier has probabilities, and a seed for each fit', async () => {
  const recipe = [folds, { model: named('nearMean', { noise: 0.01 }) }];
  const [one, two] = await Promise.all([1, 2].map(() => n4a.run(recipe, { X, y: classes }, { ...quiet, random_state: 7 })));
  const found = await n4a.predict(one, X);
  assert.deepEqual(found.class_names, ['high', 'low']);
  assert.ok(found.y_pred.filter((name, i) => name === classes[i]).length > 16);
  assert.deepEqual(found.y_proba.map((row) => found.class_names[row.indexOf(Math.max(...row))]), found.y_pred);
  assert.deepEqual(found.y_proba, (await n4a.predict(two, X)).y_proba);
  const { fits } = one.run.random_state;
  assert.equal(new Set(fits.map(({ seed }) => seed)).size, 4);
});

both('a search changes a declared parameter, and another name is refused', async () => {
  const data = { X, y }, model = named('line'), searched = { model, finetune_params: { n_trials: 3, model_params: { alpha: ['log_float', 1e-3, 10] } } };
  const tuned = await n4a.run([folds, searched], data, { ...quiet, random_state: 1 });
  const best = await n4a.results(tuned, 'best');
  assert.ok(best.final.best_params.alpha > 0);
  close((await n4a.predict(tuned, X)).y_pred, direct(X, y, best.final.best_params.alpha));
  await assert.rejects(n4a.run([folds, { model: named('line', { beta: 1 }) }], data, quiet), /beta/);
  await assert.rejects(n4a.run([folds, { model: named('none') }], data, quiet), /exports no none/);
  await assert.rejects(n4a.run([folds, { model: line.fit }], data, quiet), /operator\('\.\/file\.mjs#fit'\)/);
});

both('a transformation says how many columns it gives', async () => {
  const steps = [named('firstColumns', { count: 3 }), named('unitRange'), { model: named('line') }];
  const answer = await n4a.pipeline_columns(steps, { X, y });
  assert.deepEqual(answer.steps.slice(0, 2).map(({ gives }) => gives), [{ form: 'exact', columns: 3 }, { form: 'unknown' }]);
  const { shapes } = (await n4a.run([folds, ...steps], { X, y }, { ...quiet, random_state: 1 })).run;
  assert.deepEqual(Object.values(shapes), [[20, 3], [20, 3]]);
});

test('a controller says what it needs', () => {
  assert.throws(() => n4a.controller({ predict: () => [] }), /needs fit/);
  assert.throws(() => n4a.controller({ ...line, taks: 'regression' }), /taks/);
  assert.throws(() => n4a.controller({ ...line, task: 'ranking' }), /regression or classification/);
  assert.deepEqual(n4a.controller(line).task, ['regression']);
});

both('a module can export a transformation or a controller factory', async () => {
  const run = await n4a.run([folds, named('halve'), { model: named('makeLine') }], { X, y }, quiet);
  close((await n4a.predict(run, X)).y_pred, direct(X, y, 4));
});

both('each fit has a new controller of a factory', async () => {
  const run = await n4a.run([folds, { model: named('makeCount') }], { X, y }, quiet);
  close((await n4a.predict(run, X)).y_pred, X.map(() => [X.length]));
});

both('ml-random-forest predicts as it does alone', async () => {
  const { RandomForestRegression } = await import('ml-random-forest');
  const params = { nEstimators: 5, seed: 8, noOOB: true };
  const forest = new RandomForestRegression(params);
  forest.train(X, y);
  const model = n4a.operator('ml-random-forest#RandomForestRegression', params);
  const run = await n4a.run([folds, { model }], { X, y }, quiet);
  close((await n4a.predict(run, X)).y_pred, forest.predict(X));
});

const offset = X.map((_, i) => i), wavelengths = [501, 502, 503, 504];
const grouped = { X, y, groups: offset.map((i) => Math.floor(i / 2)), metadata: { offset, dry: offset.map((i) => i < 16) }, wavelengths };
both('a fit reads groups and the axis, and predictions read new metadata', async () => {
  const run = await n4a.run([{ split: 'kfold', params: { n_splits: 2 } }, { model: named('offset') }], grouped, quiet);
  const found = await n4a.predict(run, { X, wavelengths, metadata: { offset: y } });
  const why = await n4a.explain(run, { X, wavelengths, metadata: { offset: y } }, { sample_indices: [1, 0], n_permutations: 2 });
  close(why.prediction.flat(), [found.y_pred[1], found.y_pred[0]]);
  assert.ok(why.additivity_max_abs_error < 1e-10);
  close(found.y_pred, y.map((v) => v + 501 + y.reduce((sum, target, i) => sum + target - i, 0) / X.length));
});

both('a metadata filter precedes grouped folds', async () => {
  const run = await n4a.run([{ exclude: named('dry') }, { split: named('halves') }, { model: named('line') }], grouped, quiet);
  close((await n4a.predict(run, { X, wavelengths })).y_pred, direct(X.slice(0, 16), y.slice(0, 16)));
  const held = run.outcome.effective_plan.fold_set.folds.map((fold) => fold.validation_sample_ids);
  assert.deepEqual(held, [0, 1].map((k) => offset.slice(0, 16).filter((i) => grouped.groups[i] % 2 === k).map((i) => `s${i}`)));
});

both('a fitted filter keeps training rows', async () => {
  const run = await n4a.run([folds, { exclude: named('aboveMean') }, { model: named('line') }], { X, y }, quiet);
  const mean = y.reduce((a, b) => a + b) / y.length, kept = (_, i) => y[i] > mean;
  close((await n4a.predict(run, X)).y_pred, direct(X.filter(kept), y.filter(kept)));
});

both('a transformation makes copies for training', async () => {
  const copies = { sample_augmentation: { transformers: [named('half')], count: 1 } };
  const run = await n4a.run([folds, copies, { model: named('line') }], { X, y }, quiet);
  close((await n4a.predict(run, X)).y_pred, direct(X.concat(half.transform(null, table(X))), y.concat(y)));
});

test('two workers search a grid and refit with the final parameters', { skip }, async () => {
  const step = { model: named('line'), _grid_: { alpha: [1, 2] }, refit_params: { alpha: 0.1 } };
  const run = await n4a.run([folds, step], { X, y }, { ...quiet, n_jobs: 2, random_state: 7 });
  const grid = await n4a.results(run, 'query', { filters: { partition: 'val', fold_id: 'avg' } });
  assert.deepEqual(grid.map((row) => row.params.alpha).sort(), [1, 2]);
  const expected = direct(X, y, 0.1);
  close((await n4a.predict(run, X)).y_pred, expected);
  const explanation = await n4a.explain(run, X, { sample_indices: [0, 1], n_permutations: 3 });
  close(explanation.attributions.map((row, i) => row.flat().reduce((a, b) => a + b, explanation.expected_value[i][0])), expected.slice(0, 2));
  const other = y.map((v) => v + 3);
  const retrained = await n4a.retrain(await n4a.export(run), { X, y: other });
  close((await n4a.predict(retrained, X)).y_pred, direct(X, other, 0.1));
});

both('each source goes through the transformation', async () => {
  const sources = { a: X.map((r) => r.slice(0, 2)), b: X.map((r) => r.slice(2)) };
  const run = await n4a.run([folds, named('half'), { model: named('line') }], { X: sources, y }, quiet);
  close((await n4a.predict(run, { X: sources })).y_pred, direct(X, y, 4));
});

both('models of a stack and a residual predict as their parts do alone', async () => {
  const base = (index) => named('column', { index }), model = named('line');
  const branch = [0, 1].map((i) => [{ model: base(i) }]);
  const stack = await n4a.run([folds, { branch }, { merge: 'predictions' }, { model }], { X, y }, quiet);
  const pair = X.map((r) => r.slice(0, 2));
  close((await n4a.predict(stack, X)).y_pred, direct(pair, y, 1, pair));
  const residual = await n4a.run([folds, { residual: { base: base(0), learner: model, gate: false } }], { X, y }, quiet);
  const correction = direct(X, y.map((v, i) => v - X[i][0]));
  close((await n4a.predict(residual, X)).y_pred, correction.map(([v], i) => v + X[i][0]));
});

both('the trees and neighbours of ml give their own classes and forest probabilities', async () => {
  const ml = await import('ml'), labels = classes.map((v) => Number(v === 'low'));
  const params = { nEstimators: 7, noOOB: true, seed: 8 };
  for (const [name, options] of [['DecisionTreeClassifier', {}], ['KNN', { k: 3 }], ['RandomForestClassifier', params]]) {
    const alone = name === 'KNN' ? new ml.KNN(X, labels, options) : new ml[name](options);
    if (name !== 'KNN') alone.train(X, labels);
    const step = { model: n4a.operator(`ml#${name}`, options) };
    if (name === 'KNN') {
      await assert.rejects(n4a.run([folds, step], { X, y: classes }, quiet), /allow_training_rows_in_artifact/);
      step.allow_training_rows_in_artifact = true;
    }
    const run = await n4a.run([folds, step], { X, y: classes }, quiet);
    const found = await n4a.predict(run, X);
    assert.deepEqual(found.y_pred, alone.predict(X).map((i) => ['high', 'low'][i]));
    if (name === 'RandomForestClassifier') {
      const votes = alone.predictionValues(X).to2DArray();
      close(found.y_proba, votes.map((row) => [0, 1].map((k) => row.filter((v) => v === k).length / row.length)));
    }
  }
});

both('ml PCA and a regression tree predict as the library alone', async () => {
  const { PCA, DecisionTreeRegression } = await import('ml');
  const scores = new PCA(X).predict(X).to2DArray(), tree = new DecisionTreeRegression();
  tree.train(scores, y);
  const run = await n4a.run([folds, n4a.operator('ml#PCA'), { model: n4a.operator('ml#DecisionTreeRegression') }], { X, y }, quiet);
  close((await n4a.predict(run, X)).y_pred, tree.predict(scores));
});

test('a chart renderer sees the spectra of the dataset and of a recipe', { skip }, async (t) => {
  const renderer = named('spectra');
  const chart = await n4a.chart('spectra', { dataset: { X, y }, renderer });
  const svg = await n4a.chart(chart, { format: 'svg' });
  assert.match(svg, /20 spectra/);
  const workspace_path = await mkdtemp(join(tmpdir(), 'n4a-charts-'));
  const model = n4a.operator('n4m:models.regularized.ridge');
  const warnings = [];
  t.mock.method(console, 'warn', (message) => warnings.push(message));
  const run = await n4a.run([{ chart_2d: { renderer: named('absent') } }, { chart_2d: { renderer: renderer.class } }, { model }], { X, y }, { workspace_path });
  assert.match(warnings.join(' '), /absent/);
  assert.match(run.charts[0], /\.svg$/);
  assert.equal(await readFile(run.charts[0], 'utf8'), svg);
  await assert.rejects(n4a.chart('spectra', { dataset: { X, y }, renderer: named('absent'), format: 'svg' }), /absent/);
});

test('a page cannot start a chart renderer', async () => {
  n4a.use_wasm();
  try {
    await assert.rejects(n4a.chart('spectra', { renderer: named('spectra') }), /page cannot start a chart renderer/);
  } finally { n4a.use_wasm(false); }
});

both('ml-random-forest refuses a misspelt option before fitting', async () => {
  const model = n4a.operator('ml-random-forest#RandomForestRegression');
  const finetune_params = { sampler: 'grid', model_params: { n_estimators: [3, 5] } };
  await assert.rejects(n4a.run([folds, { model, finetune_params }], { X, y }, quiet), /n_estimators.*nEstimators/);
});

test('Node awaits a controller and restores its Map', { skip }, async () => {
  const run = await n4a.run([folds, { model: named('first') }], { X, y }, quiet);
  close((await n4a.predict(await n4a.export(run), X)).y_pred, Array(y.length).fill(y[0]));
});

test('a page refuses a promise from fit', { skip: !methods }, async () => {
  n4a.use_wasm({ methods });
  try {
    await assert.rejects(n4a.run([folds, { model: named('first') }], { X, y }, quiet), /answer fit synchronously/);
  } finally { n4a.use_wasm(false); }
});
