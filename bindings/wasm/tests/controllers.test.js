// Models of JavaScript in a recipe: several targets, weights, classes, seeds, a search and a file.
import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import * as n4a from '../src/index.js';
import { half, line, unitRange } from './controllers/models.mjs';

const skip = !process.env.NIRS4ALL_CORE_CLI && 'needs NIRS4ALL_CORE_CLI, the program of Core';
const file = fileURLToPath(new URL('./controllers/models.mjs', import.meta.url));
const named = (name, params) => n4a.operator(`${file}#${name}`, params);
const quiet = { saveArtifacts: false };

let state = 5;
const X = Array.from({ length: 20 }, () => Array.from({ length: 4 }, () => (state = state * 16807 % 2147483647) / 2147483647));
const y = X.map((row) => 3 * row[0] - row[1]), middle = [...y].sort((a, b) => a - b)[10];
const classes = y.map((value) => (value >= middle ? 'high' : 'low'));
X.forEach((row, i) => { if (y[i] >= middle) row.forEach((_, c) => { row[c] += 1; }); });
const folds = { split: { class: 'n4m:splitters.spxy_fold', params: { n_splits: 3 } } };
const table = (rows) => ({ rows: rows.length, cols: rows[0].length, values: rows.flat() });
const close = (found, expected) => {
  const [a, b] = [found, expected].map((values) => values.flat());
  assert.equal(a.length, b.length);
  a.forEach((value, i) => assert.ok(Math.abs(value - b[i]) < 1e-9, `${value} is not ${b[i]}`));
};

test('a model gives the same numbers in a recipe, after a file, and alone', { skip }, async () => {
  const two = y.map((value) => [value, 2 - value]), folder = await mkdtemp(join(tmpdir(), 'n4a-test-'));
  try {
    const made = await n4a.run([named('unitRange'), named('half'), folds, { model: named('line') }], { X, y: two }, { ...quiet, randomState: 1 });
    const scaled = table(half.transform(null, table(unitRange.transform(unitRange.fit(table(X)), table(X)))));
    const expected = line.predict(line.fit(scaled, table(two), { alpha: 1 }, {}), scaled);
    for (const model of [made, await n4a.export(made, join(folder, 'model.n4a'))]) close((await n4a.predict(model, X)).y_pred, expected);
    assert.match(Object.values(made.run.operators)[0].version, /^Node\.js /);
  } finally { await rm(folder, { recursive: true }); }
});

test('weights go to the fit', { skip }, async () => {
  const values = Object.fromEntries(X.map((_, i) => [`s${i}`, i < 10 ? 1 : 10])), model = named('line', { alpha: 0.1 });
  const weighted = await n4a.run([folds, { model, fit_inputs: { sample_weight: { values } } }], { X, y }, { ...quiet, randomState: 1 });
  const plain = await n4a.run([folds, { model }], { X, y }, { ...quiet, randomState: 1 });
  const [a, b] = await Promise.all([weighted, plain].map((one) => n4a.predict(one, X)));
  assert.ok(Math.abs(a.y_pred[0] - b.y_pred[0]) > 1e-3);
});

test('a classifier has probabilities, and a seed for each fit', { skip }, async () => {
  const recipe = [folds, { model: named('nearMean', { noise: 0.01 }) }];
  const [one, two] = await Promise.all([1, 2].map(() => n4a.run(recipe, { X, y: classes }, { ...quiet, randomState: 7 })));
  const found = await n4a.predict(one, X);
  assert.deepEqual(found.class_names, ['high', 'low']);
  assert.ok(found.y_pred.filter((name, i) => name === classes[i]).length > 16);
  assert.deepEqual(found.y_proba.map((row) => found.class_names[row.indexOf(Math.max(...row))]), found.y_pred);
  assert.deepEqual(found.y_proba, (await n4a.predict(two, X)).y_proba);
  const { fits } = one.run.random_state;
  assert.equal(new Set(fits.map(({ seed }) => seed)).size, 4);
});

test('a search changes a declared parameter, and another name is refused', { skip }, async () => {
  const data = { X, y }, model = named('line'), searched = { model, finetune_params: { n_trials: 3, model_params: { alpha: ['log_float', 1e-3, 10] } } };
  const best = await n4a.results(await n4a.run([folds, searched], data, { ...quiet, randomState: 1 }), 'best');
  assert.ok(Object.keys(best.final.best_params).length);
  await assert.rejects(n4a.run([folds, { model: named('line', { beta: 1 }) }], data, quiet), /beta/);
  await assert.rejects(n4a.run([folds, { model: named('none') }], data, quiet), /exports no none/);
  await assert.rejects(n4a.run([folds, { model: line.fit }], data, quiet), /operator\('\.\/file\.mjs#fit'\)/);
});

test('a transformation says how many columns it gives', { skip }, async () => {
  const steps = [named('firstColumns', { count: 3 }), named('unitRange'), { model: named('line') }];
  const answer = await n4a.pipelineColumns(steps, { X, y });
  assert.deepEqual(answer.steps.slice(0, 2).map(({ gives }) => gives), [{ form: 'exact', columns: 3 }, { form: 'unknown' }]);
  const { shapes } = (await n4a.run([folds, ...steps], { X, y }, { ...quiet, randomState: 1 })).run;
  assert.deepEqual(Object.values(shapes), [[20, 3], [20, 3]]);
});

test('a controller says what it needs', () => {
  assert.throws(() => n4a.controller({ predict: () => [] }), /needs fit/);
  assert.throws(() => n4a.controller({ ...line, taks: 'regression' }), /taks/);
  assert.throws(() => n4a.controller({ ...line, task: 'ranking' }), /regression or classification/);
  assert.deepEqual(n4a.controller(line).task, ['regression']);
});
