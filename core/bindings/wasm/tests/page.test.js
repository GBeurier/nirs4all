// The same functions as on a web page: Core and Methods compiled to WebAssembly, without the program of Core.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { mkdtemp, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, relative } from 'node:path';
import test, { after, before } from 'node:test';
import * as n4a from '../src/index.js';
import { load_core_native } from '../src/native.js';
import { explained, finetuned, same, tuned } from './browser-search.mjs';
import { foldsOf } from './folds.mjs';

const methods = await import('@nirs4all/methods').catch(() => null);
const skip = !methods && '@nirs4all/methods is not installed', both = skip || !process.env.NIRS4ALL_CORE_CLI && 'needs NIRS4ALL_CORE_CLI, the program of Core';
const near = (found, expected, limit = 1e-12) => {
  const [a, b] = [found, expected].map((values) => Array.from(values).flat());
  assert.equal(a.length, b.length);
  a.forEach((value, i) => assert.ok(Math.abs(value - b[i]) <= limit * Math.max(1, Math.abs(b[i])), `${value} is not ${b[i]}`));
};
const X = Array.from({ length: 24 }, (_, i) => Array.from({ length: 6 }, (_, c) => Math.sin(i * 0.7 + c) + 0.1 * i)), y = X.map((row, i) => 2 * row[0] - row[3] + (i % 3) * 0.1);
const recipe = [n4a.operator('n4m:preprocessing.scatter.snv'), { split: { class: 'n4m:splitters.spxy_fold', params: { n_splits: 3 } } },
  { model: { class: 'n4m:models.pls.pls_regression' }, _range_: [1, 3], param: 'n_components' }];
const predicted = async (model, data, options) => Array.from(await (await n4a.predict(model, data, options)).predicted);
const queries = X.slice(0, 5).map((row) => row.map((value) => value + 0.01));

before(() => { if (!skip) n4a.use_wasm({ methods }); });
after(() => n4a.use_wasm(false));

test('a page and the program of Core train the same model and read the file of each other', { skip: both }, async () => {
  const page = await n4a.run(recipe, { X, y }, { random_state: 4 }), bytes = await n4a.export(page), found = await predicted(page, queries);
  const score = await page.best.score(), variant = async (run) => (await run.models.top(1).provenance()).columns.variant, chosen = await variant(page);
  n4a.use_wasm(false);
  try {
    const native = await n4a.run(recipe, { X, y }, { random_state: 4, save_artifacts: false });
    assert.deepEqual([await variant(native), native.best.params], [chosen, page.best.params]);
    near([await native.best.score()], [score]);
    near(await predicted(native, queries), found);
    near(await predicted(bytes, queries), found);
    const other = await n4a.export(native);
    n4a.use_wasm({ methods });
    near(await predicted(other, queries), found);
  } finally { n4a.use_wasm({ methods }); }
});

test('a page trains again, transfers, calibrates and measures robustness', { skip }, async () => {
  const made = await n4a.run(recipe, { X, y }, { random_state: 4 }), names = X.map((_, i) => `n${i}`);
  const again = await n4a.retrain(await n4a.load_model(await n4a.export(made)), { X, y });
  near(await predicted(again, queries), await predicted(made, queries));
  const moved = await n4a.retrain(made, { X, y: y.map((value) => value + 1) }, { mode: 'transfer' });
  near(await predicted(moved, queries), (await predicted(made, queries)).map((value) => value + 1), 1e-9);
  const fresh = { X: X.map((row) => row.map((value) => value * 1.01)), y, sample_ids: names }, calibration = await n4a.calibrate(made, fresh, { coverages: 0.8 });
  const { rows, columns: { lower, upper } } = await (await n4a.predict_calibrated(calibration, await n4a.predict(made, queries))).intervals;
  assert.equal(rows, 5);
  assert.ok(lower.every((value, i) => value < upper[i]));
  const report = await n4a.robustness(made, fresh, { kind: 'spectral_offset', severity: 0.1 });
  assert.ok((await n4a.robustness_rows(report)).length > 1);
  assert.equal((await n4a.transform(made, queries))[0].sample_ids.length, 5);
  assert.ok((await n4a.get_keyword_registry()).length > 10);
});

test('a page reads all the scaled spectra with their bands', { skip }, async () => {
  const wavelengths = [1100, 1200, 1300, 1400, 1500, 1600], sample_ids = X.map((_, i) => `row${i}`);
  const data = await n4a.dataset(X, y, { sample_ids, wavelengths, unit: 'nm', partition: X.map((_, i) => i < 20 ? 'train' : 'test') });
  const [last, ...others] = (await n4a.run(['n4m:preprocessing.scaling.standard_scale'], data)).transformed;
  assert.equal(others.length, 0);
  assert.deepEqual(last.coordinates, wavelengths);
  assert.equal(last.unit, 'nm');
  const mean = X.slice(0, 20).reduce((sum, row) => sum + row[0], 0) / 20;
  const sd = Math.sqrt(X.slice(0, 20).reduce((sum, row) => sum + (row[0] - mean) ** 2, 0) / 20);
  assert.deepEqual([...last.sample_ids, ...last.held_out.sample_ids].sort(), [...sample_ids].sort());
  for (const { sample_ids: ids, values } of [last, last.held_out])
    near(values.map(row => row[0]), ids.map(id => (X[sample_ids.indexOf(id)][0] - mean) / sd));
});

test('a page reads the rows of a user as IO does, and follows its run', { skip }, async () => {
  const data = await n4a.dataset(X, y, { groups: X.map((_, row) => row % 4), partition: { train: X.map((_, row) => row).slice(1), test: [0] } });
  assert.deepEqual([data.toJSON().dataset.partitions.values.at(-1), data.toJSON().dataset.y.values.at(-1)], ['test', y[0]]);
  const seen = [], folds = { split: 'group_kfold', params: { n_splits: 3 } }, model = n4a.operator('n4m:models.regularized.ridge');
  await n4a.run([folds, { model }], data, { progress: (task) => seen.push(task) });
  assert.equal(seen.at(-1).folds_total, 3);
  await assert.rejects(n4a.run([folds, { model }], data, { progress: () => { throw new Error('enough'); } }), /enough/);
  await n4a.run([folds, { model }], data);
});

test('a page searches and explains with the numbers of the program of Core', { skip: both }, async () => {
  for (const [ask, limit] of [[finetuned, 1e-10], [tuned, 1e-10], [explained, 1e-9]]) {
    const page = await ask(n4a);
    n4a.use_wasm(false);
    try { same(page, await ask(n4a), limit); } finally { n4a.use_wasm({ methods }); }
  }
});

test('the callback of the trials stops a page, and the trials have no file there', { skip }, async () => {
  const tuning = { n_trials: 6, metric: 'rmse', space: { 'ridge.alpha': { type: 'float', low: 0.01, high: 10, log: true } } }, counts = [];
  const search = (more) => n4a.run([{ split: 'kfold', params: { n_splits: 3 } }, { model: n4a.operator('n4m:models.regularized.ridge'), name: 'ridge' }], { X, y }, { random_state: 3, tuning: { ...tuning, ...more } });
  await assert.rejects(search({ progress_callback: ({ checkpoint }) => counts.push(checkpoint.trials.length) < 2 }), /cancelled/);
  assert.deepEqual(counts, [1, 2]);
  await assert.rejects(search({ progress_callback: () => { throw new Error('enough'); } }), /enough/);
  await assert.rejects(search({ storage: 'trials' }), /use Node\.js/);
});

test('a page says what it cannot do', { skip }, async () => {
  for (const call of [() => n4a.run(recipe, { X, y }, { save_artifacts: true }), () => n4a.open_workspace('ws'), () => n4a.load_model('model.n4a'),
    () => n4a.run('recipe.yaml', { X, y })]) await assert.rejects(call(), /use Node\.js/);
});

test('a page reads and writes the calibration of a file as the program of Core', { skip: both }, async () => {
  const folder = await mkdtemp(join(tmpdir(), 'n4a-test-')), names = X.map((_, i) => `n${i}`), fresh = { X: X.map((row) => row.map((value) => value * 1.01)), y, sample_ids: names };
  n4a.use_wasm(false);
  try {
    const run = await n4a.run(recipe, { X, y }, { random_state: 4, save_artifacts: false }), plain = await n4a.export(run, join(folder, 'model.n4a')), path = join(folder, 'calibrated.n4a');
    await n4a.calibrate(plain, fresh, { coverages: 0.8, archive: path });
    const audit = async (file) => {
      const found = await n4a.predict_calibrated(file, await n4a.predict(file, queries));
      const { columns: { lower, upper } } = await found.intervals;
      return [Array.from(lower), Array.from(upper), await n4a.robustness_rows(await n4a.robustness(file, { ...fresh, sample_ids: names.map((name) => `other ${name}`) }, { kind: 'spectral_offset', severity: 0.1 }))];
    };
    const native = await audit(path), [bytes, bare] = [path, plain].map((name) => new Uint8Array(readFileSync(name)));
    n4a.use_wasm({ methods });
    same(await audit(bytes), native, 1e-10);
    // The page calibrates the same model, and the program reads the file of the page.
    const made = await n4a.calibrate(bare, fresh, { coverages: 0.8, archive: true }), seen = await predicted(bare, fresh.X, { sample_ids: names });
    const own = [y, seen, names, { coverages: 0.8, model: bare, archive: true }], mine = await n4a.calibrate_predictions(...own);
    assert.deepEqual([made, mine].map((file) => file instanceof Uint8Array), [true, true]);
    await assert.rejects(n4a.calibrate(bare, fresh, { archive: 'new.n4a' }), /`archive: true`/);
    // Calibration rows that trained the model leave no guarantee. A file without the names of its rows says that nobody checked.
    const inside = await n4a.run(recipe, { X, y }, { random_state: 4 }), whole = await inside.export(undefined, { contents: 'results' });
    const sample_ids = X.map((_, i) => `s${i}`), checked = async (model, data, options) => {
      const { guarantee, training_overlap, warnings } = await n4a.calibrate(model, { X, y, ...data }, { coverages: 0.8, ...options });
      assert.match(warnings.join(), guarantee === 'invalidated' ? /used to train or select this model/ : /nobody could check/);
      return [guarantee, training_overlap];
    };
    const all = ['invalidated', `${X.length} of ${X.length} calibration samples were used to train or select this model`];
    for (const model of [inside, inside.best, whole]) assert.deepEqual(await checked(model), all);
    assert.deepEqual(await checked(bare, { sample_ids }, { training_ids: sample_ids }), all);
    assert.deepEqual(await checked(bare), ['active', 'not checked']);
    n4a.use_wasm(false);
    for (const file of [made, mine, await n4a.calibrate_predictions(...own)]) same(await audit(file), native, 1e-10);
    await assert.rejects(n4a.apply_calibration(bare, [1], ['q']), /no readable calibration/);
  } finally { n4a.use_wasm({ methods }); await rm(folder, { recursive: true }); }
});

test('a page draws the pictures of the program of Core', { skip: both }, async () => {
  const data = { X, y }, page = await n4a.run(recipe, data, { random_state: 4 }), files = await page.save();
  const drawn = async (run) => {
    const found = {};
    for (const name of ['measured_predicted', 'residuals', 'top_models', 'score_heatmap', 'score_distribution', 'candlestick', 'pipeline_diagram', 'folds', 'targets']) found[name] = await run.models.chart(name);
    for (const name of ['spectra', 'spectral_distribution', 'targets']) found[`${name} of the dataset`] = await n4a.chart(name, { dataset: data });
    return [found, await n4a.chart(found.top_models, { format: 'svg' })];
  };
  const [charts, picture] = await drawn(page);
  assert.equal(await page.models.chart('top_models', { format: 'svg' }), picture);
  assert.match(picture, /^<svg/);
  await assert.rejects(n4a.chart('spectra', { dataset: data, file: 's.svg' }), /writes no file/);
  await assert.rejects(page.models.chart('residuals', 's.svg'), /writes no file/);
  await assert.rejects(page.models.chart('no_such_chart'), /no_such_chart/);
  n4a.use_wasm(false);
  try {
    const [native, other] = await drawn(await n4a.open_results(files));
    same(charts, native, 1e-9);
    assert.equal(await n4a.chart(charts.top_models, { format: 'svg' }), picture);
    assert.equal(other.length > 1000, true);
  } finally { n4a.use_wasm({ methods }); }
});

test('a page opens the files of saved results', { skip: both }, async () => {
  const folder = await mkdtemp(join(tmpdir(), 'n4a-test-'));
  n4a.use_wasm(false);
  try {
    const run = await n4a.run(recipe, { X, y }, { save_artifacts: false }), saved = await run.save(join(folder, 'one'));
    const entries = (await readdir(saved, { recursive: true, withFileTypes: true })).filter((entry) => entry.isFile()).map((entry) => join(entry.parentPath, entry.name));
    const files = Object.fromEntries(entries.map((file) => [relative(saved, file), new Uint8Array(readFileSync(file))]));
    const expected = [await run.best.score(), ...await run.best.predictions('train').predicted], answers = await predicted(run, queries);
    n4a.use_wasm({ methods });
    const opened = await n4a.open_results(files);
    assert.deepEqual([await opened.best.score(), ...await opened.best.predictions('train').predicted], expected);
    near(await predicted(opened, queries), answers);
    // Without its model, or with a changed one, the results stay and nothing predicts.
    const model = Object.keys(files).find((name) => name.endsWith('.n4a')), { [model]: bytes, ...others } = files;
    const changed = bytes.slice();
    changed[changed.length >> 1] ^= 1;
    for (const damaged of [others, { ...others, [model]: changed }]) await assert.rejects(async () => predicted(await n4a.open_results(damaged), queries));
    await assert.rejects(n4a.open_results({}));
  } finally { n4a.use_wasm({ methods }); await rm(folder, { recursive: true }); }
});

test('SHAP values add up to the predictions of a linear model and of a fitted pipeline', { skip }, async () => {
  // The rows are stored in another order than the requested one.
  const source = { sample_ids: ['b', 'a', 'c'], x: [1, 2, 0, 4, 3, -1], cols: 2 };
  const explain = (model) => n4a.command('numerical-procedure-run', {}, { source, sample_ids: ['a', 'c'], operation: { method_id: 'diagnostics.explain.linear_shap', model, groups: null } });
  // y = 2 x1 - 3 x2 + 1 with the reference (0.5, 1): each value is coefficient * (x - reference).
  const { sample_ids: ids, outputs } = await explain({ kind: 'affine', coefficients: [2, -3], intercept: [1], reference: [0.5, 1] });
  assert.deepEqual(ids, ['a', 'c']);
  near([...outputs.attributions, ...outputs.expected.data, ...outputs.predictions.data], [-1, -9, 5, 6, -1, -1, -11, 10]);

  const rows = [0, 0, 0, 1, 1, 0, 1, 1], pipeline = [{ class: 'n4m:models.regularized.ridge', params: {} }];
  const model = methods.RolePipeline.fromSteps(pipeline).fit({ data: Float64Array.from(rows), rows: 4, cols: 2 }, { data: Float64Array.of(0, 1, 2, 6), rows: 4, cols: 1 });
  const { n4me, methodId } = model.exportStates({ allow_training_rows: false })[0], { sha256_bytes: digest } = await load_core_native();
  const fitted = { schema: 'nirs4all.n4m.trained_pipeline.v8', recipe: { pipeline }, n_features: 2,
    states: [{ method_id: methodId, n4me_base64: Buffer.from(n4me).toString('base64'), sha256: digest(n4me), contains_training_rows: false }] };
  const background = { sample_ids: ['b0', 'b1', 'b2', 'b3'], x: rows, cols: 2 };
  const { attributions: a, expected, predictions } = (await explain({ kind: 'pipeline', fitted, background })).outputs;
  near([a[0] + a[1] + expected.data[0], a[2] + a[3] + expected.data[1]], predictions.data);
  near(model.predict({ data: Float64Array.of(0, 4, 3, -1), rows: 2, cols: 2 }).data, predictions.data);
  // On an additive model, permutations with the same background give the exact values.
  const { outputs: sampled } = await n4a.command('numerical-procedure-run', {}, { source, sample_ids: ['a', 'c'], operation: {
    method_id: 'diagnostics.explain.model_agnostic', fitted, background, groups: null, method: 'permutation', baseline: 'background',
    n_permutations: 5, n_coalitions: 0, max_batch_rows: 7, seed: 93 } });
  near(sampled.attributions, a);
  fitted.states[0].sha256 = '0'.repeat(64);
  await assert.rejects(explain({ kind: 'pipeline', fitted, background }), /checksum/);
  model.dispose();
});

test('a changed fitted state is refused', { skip }, async () => {
  const bytes = await n4a.export(await n4a.run([{ model: n4a.operator('n4m:models.pls.pls_regression', { n_components: 2 }) }], { X, y }));
  await predicted(bytes, queries);
  // The members of the file are stored as they are: the fitted state starts with its own name.
  const at = Buffer.from(bytes).indexOf('N4ME');
  assert.ok(at > 0);
  const changed = bytes.slice();
  changed[at + 40] ^= 1;
  await assert.rejects(predicted(changed, queries));
});

test('a page runs a JavaScript forest after Methods and predicts from its saved bytes', { skip }, async () => {
  const model = n4a.operator('ml-random-forest#RandomForestRegression', { nEstimators: 7, noOOB: true });
  const steps = [recipe[0], recipe[1], { model }], tasks = [];
  const page = await n4a.run(steps, { X, y }, { random_state: 4, progress: (task) => tasks.push(task) });
  assert.ok(tasks.length);
  const expected = await predicted(page, queries);
  const bytes = await n4a.export(page);
  near(await predicted(await n4a.load_model(bytes), queries), expected);
  if (!both) {
    n4a.use_wasm(false);
    try {
      const native = await n4a.run(steps, { X, y }, { random_state: 4, save_artifacts: false });
      near(await predicted(native, queries), expected);
      near(await predicted(bytes, queries), expected);
      const score = await native.best.score();
      const saved = await n4a.export(native);
      n4a.use_wasm({ methods });
      near(await predicted(saved, queries), expected);
      near([score], [await page.best.score()]);
    } finally { n4a.use_wasm({ methods }); }
  }
});

test('a page fits its own classes per fold and restores the fitted fields', { skip }, async () => {
  class Center {
    fit(x) { this.first = x.values[0]; }
    transform(x) { return Array.from({ length: x.rows }, (_, i) => [x.values[i * x.cols] - this.first]); }
  }
  class Mean {
    fit(x, y) { this.level = y.values.reduce((a, b) => a + b) / y.rows; }
    predict(x) { return Array.from(x.values, (value) => this.level + value); }
  }
  n4a.use_wasm({ methods, operators: { Center, Mean } });
  try {
    const pipeline = [n4a.operator('Center'), recipe[1], { model: n4a.operator('Mean') }];
    const preview = await n4a.chart('folds', { dataset: { X, y }, pipeline, random_state: 3 });
    const run = await n4a.run(pipeline, { X, y }, { random_state: 3 });
    assert.deepEqual(preview.folds, (await foldsOf(run)).map(([train_sample_ids, validation_sample_ids], i) => ({ fold_id: `fold${i}`, metadata: {}, train_sample_ids, validation_sample_ids })));
    const expected = queries.map(([a]) => y.reduce((a, b) => a + b) / y.length + a - X[0][0]);
    near(await predicted(run, queries), expected);
    near(await predicted(await n4a.export(run), queries), expected);
  } finally { n4a.use_wasm({ methods }); }
});

test('a page refuses a fitted state that JSON would change', { skip }, async () => {
  const mean = (state, x) => Array(x.rows).fill(0), fits = { Lookup: () => new Map([[1, 2]]), Slopes: () => ({ slopes: new Float64Array(2) }), Empty: () => [0 / 0], Holes: () => [, 1], Link: () => ({ link: Math.exp }) };
  const operators = Object.fromEntries(Object.entries(fits).map(([name, fit]) => [name, n4a.controller({ fit, predict: mean })]));
  n4a.use_wasm({ methods, operators });
  try {
    for (const [name, found] of [['Lookup', /a Map in state/], ['Slopes', /a Float64Array in slopes/], ['Empty', /NaN in 0/], ['Holes', /undefined in 0/], ['Link', /a function in link/]])
      await assert.rejects(n4a.run([{ model: n4a.operator(name) }], { X, y }, { random_state: 3 }), found);
  } finally { n4a.use_wasm({ methods }); }
});

test('a page needs consent to save the training points of ml-knn', { skip }, async () => {
  const model = n4a.operator('ml-knn', { k: 3 }), data = { X, y: y.map((v) => v > 1 ? 'high' : 'low') };
  await assert.rejects(n4a.run([{ model }], data), /allow_training_rows_in_artifact/);
  const run = await n4a.run([{ model, allow_training_rows_in_artifact: true }], data, { random_state: 4 });
  assert.deepEqual(await predicted(await n4a.export(run), queries), await predicted(run, queries));
});

test('a page loads the models named only in a search and reports each trial', { skip }, async () => {
  const tree = n4a.operator('ml-cart#DecisionTreeRegression');
  const forest = n4a.operator('ml-random-forest#RandomForestRegression', { nEstimators: 5, noOOB: true });
  const trials = [], tuning = { sampler: 'grid', space: { model: [tree, forest], 'model.maxDepth': [2, 4] },
    progress_callback: ({ checkpoint }) => trials.push(checkpoint.trials.length) };
  const page = await n4a.run([recipe[1], { model: tree }], { X, y }, { random_state: 7, tuning });
  assert.deepEqual(trials, [1, 2, 3]);
  const expected = await predicted(page, queries);
  near(await predicted(await n4a.export(page), queries), expected);
});

test('Node and a page exchange JavaScript controllers with JSON state', { skip: both }, async () => {
  const file = './tests/controllers/models.mjs';
  const steps = [n4a.operator(`${file}#unitRange`), { model: n4a.operator(`${file}#line`) }];
  const train = () => n4a.run(steps, { X, y }, { random_state: 7, save_artifacts: false });
  const page = await train(), bytes = await n4a.export(page), expected = await predicted(page, queries);
  n4a.use_wasm(false);
  try {
    near(await predicted(bytes, queries), expected);
    const saved = await n4a.export(await train());
    n4a.use_wasm({ methods });
    near(await predicted(saved, queries), expected);
  } finally { n4a.use_wasm({ methods }); }
});
