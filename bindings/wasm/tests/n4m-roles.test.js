// Generic n4m role recipes and the cross-language trained envelope v8.
//
// The negative envelope cases (recipe/state mismatch, empty pipeline, feature
// permutation, training rows without opt-in, multi-target routing) replay the
// Methods shared fixture n4m_role_pipeline_methods.json and are identical in
// the Python, JS/WASM and Rust suites, as are the label-table, n_features, NUL
// column-name, ragged-shape and attested-recipe mutations.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import {
  N4M_TRAINED_PIPELINE_SCHEMA,
  N4mRolePipeline,
  loadPipelineDefinition,
  n4mRoleCapabilities,
  portableClassNames,
} from '../src/index.js';
import { checkSpectra, spectralAxis as walkSpectralAxis } from '../src/n4m-role-spectra.js';
import { requireMethodsArtifact } from './methods-artifact.js';

const fixtures = new URL('../../../tests/parity/', import.meta.url);
const read = (path) => JSON.parse(readFileSync(new URL(path, fixtures), 'utf8'));
const pythonTrained = read('fixtures/n4m_roles_v8_python_trained.json');
const pythonNamed = read('fixtures/n4m_roles_v8_python_named.json');
const namedRefit = read('expected/n4m_roles_v8_named_refit_methods139.json');
const shared = read('fixtures/n4m_role_pipeline_methods.json');
const rTrained = read('fixtures/n4m_roles_v8_r_trained.json');
const rOracle = read('expected/n4m_roles_v8_r_trained_oracle.json');
const methods110 = read('expected/n4m_roles_methods110.json');
const cases = Object.fromEntries(shared.cases.map((item) => [item.name, item]));

const matrix = (rows, featureNames) => ({ X: rows, rows: rows.length, cols: rows[0].length, featureNames });
const maxAbsDiff = (actual, expected) => {
  assert.equal(actual.length, expected.length);
  return Math.max(...actual.map((value, i) => Math.abs(value - expected[i])));
};
const escape = (text) => new RegExp(text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));

// A v8 envelope of Methods fixture states: {method_id, n4me_base64, contains_training_rows}
// or bare base64 bytes, then labelled with their recipe step.
function envelope(steps, states, featureNames, classNames) {
  const stateful = steps.map((step) => step.class.slice(4)).filter((id) => !id.startsWith('filters.'));
  const entries = states.slice(0, stateful.length).map((state, i) => {
    const entry = typeof state === 'string' ? { method_id: stateful[i], n4me_base64: state } : { ...state };
    entry.sha256 = createHash('sha256').update(Buffer.from(entry.n4me_base64, 'base64')).digest('hex');
    return entry;
  });
  if (classNames) entries.at(-1).class_names = classNames;
  const document = { schema: N4M_TRAINED_PIPELINE_SCHEMA, recipe: { pipeline: steps }, n_features: shared.x_train[0].length };
  if (featureNames) document.feature_names = featureNames;
  document.states = entries;
  return document;
}

// The envelope without its N4ME bytes (they record the writing ABI).
function withoutBytes(document) {
  const copy = structuredClone(document);
  copy.states.forEach((state) => {
    delete state.n4me_base64;
    delete state.sha256;
  });
  return copy;
}

async function loadMethods(t) {
  const artifact = requireMethodsArtifact(t);
  if (!artifact) return null;
  const methods = await import(artifact.indexUrl.href);
  if (typeof methods.RolePipeline !== 'function') {
    const message = 'the Methods JS/WASM build predates ABI 2.14 role pipelines';
    if (process.env.NIRS4ALL_CORE_REQUIRE_METHODS_PARITY === '1') throw new Error(message);
    t.skip(message);
    return null;
  }
  await methods.loadModule();
  return methods;
}

test('n4m:<method id> tokens resolve through the Methods manifest', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const recipe = pythonTrained.regression.envelope.recipe;

  assert.deepEqual(portableClassNames(recipe), [
    'n4m:filters.y_outlier', 'n4m:preprocessing.scatter.snv', 'n4m:filters.variance', 'n4m:models.pls.cppls',
  ]);
  assert.deepEqual(loadPipelineDefinition(recipe, { methods }).pipeline, recipe.pipeline);
  assert.throws(
    () => loadPipelineDefinition({ pipeline: ['n4m:not.a.method'] }, { methods }),
    /outside the current nirs4all-core portable subset: n4m:not\.a\.method$/,
  );

  const capabilities = await n4mRoleCapabilities({ methods });
  const cppls = capabilities.find((item) => item.token === 'n4m:models.pls.cppls');
  assert.deepEqual(cppls.roles, ['regressor']);
  assert.ok(cppls.parameters.includes('n_components'));
  assert.ok(capabilities.every((item) => !item.roles.includes('splitter')));
});

test('WASM replays envelopes written before the additive fields', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const xTest = matrix(pythonTrained.x_test);

  const regression = await N4mRolePipeline.fromJSON(pythonTrained.regression.envelope, { methods });
  const predicted = regression.predict(xTest);
  assert.equal(predicted.cols, 1);
  assert.ok(maxAbsDiff(predicted.data, pythonTrained.regression.predict) <= 1e-12);
  assert.equal(regression.featureNames, undefined);
  const rewritten = regression.toJSON();
  assert.equal('feature_names' in rewritten, false);
  assert.deepEqual(rewritten.states.map((state) => state.contains_training_rows), [false, false, false]);
  rewritten.states.forEach((state) => delete state.contains_training_rows);
  assert.deepEqual(withoutBytes(rewritten), withoutBytes(pythonTrained.regression.envelope));
  regression.dispose();

  const classification = await N4mRolePipeline.fromJSON(
    JSON.stringify(pythonTrained.classification.envelope), { methods });
  assert.deepEqual(classification.predict(xTest).labels, pythonTrained.classification.predict);
  classification.dispose();

  await assert.rejects(N4mRolePipeline.fromJSON(rTrained, { methods }), /scale_x/);
  const migrated = structuredClone(rTrained);
  Object.assign(migrated.recipe.pipeline[2].params, methods110.r_refit.params);
  const fromR = await N4mRolePipeline.fromJSON(migrated, { methods });
  assert.ok(maxAbsDiff(fromR.predict(matrix(rOracle.x_test)).data, rOracle.predict) <= 1e-12);
  fromR.dispose();
});

test('JS-trained v8 envelopes round trip and match the Python fits', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const xTrain = pythonTrained.x_train;
  const xTest = matrix(pythonTrained.x_test);

  for (const [name, tolerance] of [['regression', 1e-9], ['classification', 0]]) {
    const { envelope: expectedEnvelope, y_train: yTrain, predict: expected } = pythonTrained[name];
    const fitted = await N4mRolePipeline.fit(expectedEnvelope.recipe, { ...matrix(xTrain), y: yTrain }, { methods });
    const text = JSON.stringify(fitted);
    const document = JSON.parse(text);
    assert.ok(document.states.every((state) => state.contains_training_rows === false));
    document.states.forEach((state) => delete state.contains_training_rows);
    assert.deepEqual(withoutBytes(document), withoutBytes(expectedEnvelope));

    const replayed = await N4mRolePipeline.fromJSON(text, { methods });
    const live = fitted.predict(xTest);
    assert.deepEqual(replayed.predict(xTest), live);
    if (name === 'regression') {
      assert.ok(maxAbsDiff(live.data, expected) <= tolerance);
      const retrained = await replayed.retrain({ ...matrix(xTrain), y: yTrain }, { methods });
      assert.deepEqual(retrained.predict(xTest), live);
      retrained.dispose();
    } else {
      assert.deepEqual(live.labels, expected);
    }
    fitted.dispose();
    replayed.dispose();
  }
});

test('the Python-trained named envelope keeps column identity and training rows', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const names = pythonNamed.feature_names;
  const replayed = await N4mRolePipeline.fromJSON(pythonNamed.envelope, { methods });
  assert.deepEqual(replayed.featureNames, names);
  assert.ok(maxAbsDiff(replayed.predict(matrix(pythonNamed.x_test, names)).data, pythonNamed.predict) <= 1e-12);
  assert.throws(() => replayed.toJSON(), /retains training rows/);
  assert.throws(() => JSON.stringify(replayed), /retains training rows/);
  const rewritten = replayed.toJSON({ allowTrainingRows: true });
  assert.deepEqual(rewritten.feature_names, names);
  assert.deepEqual(withoutBytes(rewritten), withoutBytes(pythonNamed.envelope));
  replayed.dispose();

  const refit = await N4mRolePipeline.fit(
    pythonNamed.envelope.recipe, { ...matrix(pythonNamed.x_train, names), y: pythonNamed.y_train }, { methods });
  assert.deepEqual(refit.featureNames, names);
  assert.equal(createHash('sha256').update(readFileSync(new URL('fixtures/n4m_roles_v8_python_named.json', fixtures))).digest('hex'), namedRefit.input_sha256);
  assert.ok(maxAbsDiff(refit.predict(matrix(pythonNamed.x_test, names)).data, namedRefit.predict) <= 1e-9);
  refit.dispose();
});

test('WASM replays the Methods shared pipelines', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const xTest = matrix(shared.x_test, shared.feature_names);
  const { regression, classification } = shared;
  const fromRegression = await N4mRolePipeline.fromJSON(
    envelope(regression.steps, regression.states, shared.feature_names), { methods });
  assert.ok(maxAbsDiff(fromRegression.predict(xTest).data, regression.predict) <= 1e-9);
  fromRegression.dispose();
  const fromClassification = await N4mRolePipeline.fromJSON(
    envelope(classification.steps, classification.states, shared.feature_names, classification.class_names), { methods });
  assert.deepEqual(fromClassification.predict(xTest).labels, classification.predict);
  assert.deepEqual(fromClassification.toJSON().states.at(-1).class_names, classification.class_names);
  fromClassification.dispose();
});

test('multi-target Y reaches supervised transformers (F06)', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const item = cases.multi_target_supervised_transformer;
  const fitted = await N4mRolePipeline.fit({ pipeline: item.steps }, { ...matrix(shared.x_train), y: shared.y2_train }, { methods });
  const predicted = fitted.predict(matrix(shared.x_test));
  assert.equal(predicted.cols, 2);
  assert.ok(maxAbsDiff(predicted.data, methods110.multi_target.predict.flat()) <= 1e-9);
  const replayed = await N4mRolePipeline.fromJSON(JSON.stringify(fitted), { methods });
  assert.deepEqual(replayed.predict(matrix(shared.x_test)), predicted);
  fitted.dispose();
  replayed.dispose();
});

test('the storage of a matrix does not change the result', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const recipe = { pipeline: cases.multi_target_supervised_transformer.steps };
  // A view that starts inside its buffer: its byteOffset must be read.
  const view = (values) => {
    const buffer = new Float64Array(values.length + 5).fill(9);
    buffer.set(values, 3);
    return buffer.subarray(3, 3 + values.length);
  };
  for (const store of [(values) => values, Float64Array.from.bind(Float64Array), view]) {
    const data = (rows) => ({ X: store(rows.flat()), rows: rows.length, cols: rows[0].length });
    const fitted = await N4mRolePipeline.fit(recipe, { ...data(shared.x_train), y: shared.y2_train }, { methods });
    const predicted = fitted.predict(data(shared.x_test));
    assert.ok(maxAbsDiff(predicted.data, methods110.multi_target.predict.flat()) <= 1e-9);
    fitted.dispose();
  }
});

test('missing and infinite numbers are refused, and so is a disposed model', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const recipe = { pipeline: cases.multi_target_supervised_transformer.steps };
  const fit = (X, y) => N4mRolePipeline.fit(recipe, { ...matrix(X), y }, { methods });
  const put = (rows, i, j, cell) => rows.with(i, rows[i].with(j, cell));
  const fitted = await fit(shared.x_train, shared.y2_train);
  for (const cell of [Number.NaN, Infinity, -Infinity]) {
    await assert.rejects(fit(put(shared.x_train, 2, 3, cell), shared.y2_train), /X contains NaN or Inf at row 2 col 3/);
    await assert.rejects(fit(shared.x_train, put(shared.y2_train, 3, 1, cell)), /Y contains NaN or Inf at row 3 col 1/);
    assert.throws(() => fitted.predict(matrix(put(shared.x_test, 1, 2, cell))), /X contains NaN or Inf at row 1 col 2/);
  }
  fitted.dispose();
  assert.throws(() => fitted.predict(matrix(shared.x_test)), /not fitted/);
});

test('invalid recipes are refused (F05)', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  // Methods 1.7 admits transform-only recipes. The historical F05 case
  // still lacks the terminal model required for prediction.
  const transforms = await N4mRolePipeline.fit({ pipeline: cases.missing_terminal.steps },
    { ...matrix(shared.x_train), y: shared.y_train }, { methods });
  try {
    const x = matrix(shared.x_test);
    const out = transforms.pipeline.transform({ data: Float64Array.from(x.X.flat()), rows: x.rows, cols: x.cols });
    assert.deepEqual([out.rows, out.cols], [x.rows, x.cols]);
    assert.throws(() => transforms.predict(x), /n4m error 10: unsupported operation/);
  } finally { transforms.dispose(); }
  for (const name of ['empty_recipe', 'wrong_role_order']) {
    await assert.rejects(
      N4mRolePipeline.fit({ pipeline: cases[name].steps }, { ...matrix(shared.x_train), y: shared.y_train }, { methods }),
      escape(cases[name].message), name);
  }
  await assert.rejects(N4mRolePipeline.fromJSON(envelope([], []), { methods }), /at least one step/);
  await assert.rejects(
    N4mRolePipeline.fit({ pipeline: ['sklearn.cross_decomposition.PLSRegression'] }, { ...matrix(shared.x_train), y: shared.y_train }, { methods }),
    /n4m:<method id> steps only/);
});

test('states that contradict the recipe are refused (F05)', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  for (const name of ['recipe_param_differs_from_state', 'method_mismatch', 'state_count_mismatch']) {
    await assert.rejects(
      N4mRolePipeline.fromJSON(envelope(cases[name].steps, cases[name].states), { methods }), escape(cases[name].message), name);
  }
  const { steps, states } = shared.regression;
  const contradicting = structuredClone(states);
  contradicting[0].contains_training_rows = true;
  await assert.rejects(N4mRolePipeline.fromJSON(envelope(steps, contradicting), { methods }), /contains_training_rows/);
});

test('permuted or missing columns are refused (F03)', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const { steps, states } = shared.regression;
  const pipeline = await N4mRolePipeline.fromJSON(envelope(steps, states, shared.feature_names), { methods });
  const permuted = cases.feature_name_permutation;
  assert.throws(() => pipeline.predict(matrix(shared.x_test, permuted.feature_names)), escape(permuted.message));
  assert.throws(() => pipeline.predict(matrix(shared.x_test.map((row) => row.slice(0, -1)))), escape(cases.width_mismatch.message));
  pipeline.dispose();

  const fitted = await N4mRolePipeline.fit({ pipeline: steps }, { ...matrix(shared.x_train, shared.feature_names), y: shared.y_train }, { methods });
  const replayed = await N4mRolePipeline.fromJSON(JSON.stringify(fitted), { methods });
  assert.deepEqual(replayed.featureNames, shared.feature_names);
  assert.throws(() => replayed.predict(matrix(shared.x_test, permuted.feature_names)), /reordered/);
  fitted.dispose();
  replayed.dispose();
});

test('training rows need the export opt-in (F10)', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const item = cases.training_rows_without_opt_in;
  const fitted = await N4mRolePipeline.fit({ pipeline: item.steps }, { ...matrix(shared.x_train), y: shared[item.y] }, { methods });
  assert.throws(() => fitted.toJSON(), escape(item.message));
  const document = fitted.toJSON({ allowTrainingRows: true });
  assert.deepEqual(document.states.map((state) => state.contains_training_rows), [false, true]);
  const replayed = await N4mRolePipeline.fromJSON(document, { methods });
  assert.deepEqual(replayed.predict(matrix(shared.x_test)), fitted.predict(matrix(shared.x_test)));
  fitted.dispose();
  replayed.dispose();
});

test('tampered or foreign envelopes are refused', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const source = pythonTrained.regression.envelope;

  await assert.rejects(N4mRolePipeline.fromJSON({ ...source, schema: 'nirs4all.n4m.trained_pipeline.v7' }, { methods }),
    /Unsupported trained n4m pipeline envelope/);
  const tampered = structuredClone(source);
  tampered.states[0].sha256 = '0'.repeat(64);
  await assert.rejects(N4mRolePipeline.fromJSON(tampered, { methods }), /fails its checksum/);
  const relabelled = structuredClone(source);
  relabelled.states[0].method_id = 'preprocessing.scatter.msc';
  await assert.rejects(N4mRolePipeline.fromJSON(relabelled, { methods }), /does not match its recipe step/);
  await assert.rejects(N4mRolePipeline.fromJSON({ ...source, n_features: 3 }, { methods }), /n_features/);
});

// The Python-trained classification envelope with its label table replaced.
function withClassNames(source, classNames) {
  const document = structuredClone(source);
  document.states.at(-1).class_names = classNames;
  return document;
}

test('label tables that contradict the states are refused (R05)', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const source = pythonTrained.classification.envelope;
  const xTest = matrix(pythonTrained.x_test);
  for (const [classNames, message] of [
    [[], 'class_names must be a non-empty list of labels'],
    ['high', 'class_names must be a non-empty list of labels'],
    [null, 'class_names must be a non-empty list of labels'],
    [['only'], 'class id 1 has no entry in class_names (1 labels)'],
    [['same', 'same'], 'class label "same" is duplicated'],
    [[1.5, 1.5], 'class label 1.5 is duplicated'],
    [['high', 2], 'class_names mixes strings and numbers'],
    [[1e17, 1.5], 'is not exactly representable as float64'],
    [['high', null], 'class label null is not a string or a finite number'],
    [[true, false], 'class label true is not a string or a finite number'],
    [['high', Number.NaN], 'class label NaN is not a string or a finite number'],
  ]) {
    await assert.rejects(N4mRolePipeline.fromJSON(withClassNames(source, classNames), { methods }),
      escape(message), JSON.stringify(classNames));
  }

  // Index = class id: a longer table keeps the slots of labels a filter removed,
  // and finite numbers are labels too.
  const longer = await N4mRolePipeline.fromJSON(withClassNames(source, ['a', 'b', 'c']), { methods });
  assert.equal(longer.predict(xTest).labels.length, xTest.rows);
  longer.dispose();
  const numeric = await N4mRolePipeline.fromJSON(JSON.stringify(withClassNames(source, [0.5, 1.5])), { methods });
  assert.deepEqual(numeric.predict(xTest).labels,
    pythonTrained.classification.predict.map((label) => (label === 'high' ? 0.5 : 1.5)));
  assert.deepEqual(numeric.toJSON().states.at(-1).class_names, [0.5, 1.5]);
  numeric.dispose();

  // States fitted on class ids 10 and 20 have no entry in a two-label table.
  const ids = pythonTrained.classification.y_train.map((label) => (label === 'high' ? 10 : 20));
  const byIds = await N4mRolePipeline.fit(source.recipe, { ...matrix(pythonTrained.x_train), y: ids }, { methods });
  const document = byIds.toJSON();
  assert.equal('class_names' in document.states.at(-1), false);
  byIds.dispose();
  await assert.rejects(N4mRolePipeline.fromJSON(withClassNames(document, ['high', 'low']), { methods }),
    /class id 10 has no entry in class_names \(2 labels\)/);
  await assert.rejects(
    N4mRolePipeline.fromJSON(withClassNames(pythonTrained.regression.envelope, ['high', 'low']), { methods }),
    /class_names label the classes of a final classifier/);
});

test('envelope widths are positive JSON integers (R16)', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const source = pythonTrained.regression.envelope;
  for (const [value, shown] of [[24.9, '24.9'], ['24', '"24"'], [true, 'true'], [0, '0'], [-24, '-24'], [null, 'null']]) {
    await assert.rejects(N4mRolePipeline.fromJSON({ ...source, n_features: value }, { methods }),
      escape(`n_features must be a positive JSON integer, got ${shown}`), String(value));
  }
  const { n_features: _, ...missing } = source;
  await assert.rejects(N4mRolePipeline.fromJSON(missing, { methods }), /n_features must be a positive JSON integer/);
});

test('column names with NUL are refused before the native call', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const { steps, states } = shared.regression;
  const names = [...shared.feature_names];
  names[3] = 'nm1006\0';
  await assert.rejects(N4mRolePipeline.fromJSON(envelope(steps, states, names), { methods }), /contains a NUL character/);
  await assert.rejects(
    N4mRolePipeline.fit({ pipeline: steps }, { ...matrix(shared.x_train, names), y: shared.y_train }, { methods }),
    /contains a NUL character/);
  const pipeline = await N4mRolePipeline.fromJSON(envelope(steps, states, shared.feature_names), { methods });
  assert.throws(() => pipeline.predict(matrix(shared.x_test, names)), /contains a NUL character/);
  pipeline.dispose();
});

test('ragged or contradictory X and Y are refused before flattening (R04, F02)', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const recipe = { pipeline: [{ class: 'n4m:models.regularized.ridge', params: { alpha: 1 } }] };
  const X = shared.x_train;
  const y = shared.y2_train;
  const fit = (dataset) => N4mRolePipeline.fit(recipe, { ...matrix(X), y, ...dataset }, { methods });
  (await fit({})).dispose();

  // Rows of widths 1 and 3 keep the n*q total but shift every later sample.
  const ragged = structuredClone(y);
  ragged[1] = [10];
  ragged[2] = [20, 21, 22];
  await assert.rejects(fit({ y: ragged }), /y row 1 has 1 targets but row 0 has 2/);
  await assert.rejects(fit({ y: y.slice(1) }), /y has 35 rows but X has 36/);
  await assert.rejects(fit({ y: [...y, y[0]] }), /y has 37 rows but X has 36/);
  await assert.rejects(fit({ y: y.map(() => []) }), /y rows must hold at least one target/);
  await assert.rejects(fit({ y: y.map((row) => row[0]).slice(1) }), /y must have length 36/);

  const extraColumn = X.map((row) => [...row, 123]);
  await assert.rejects(fit({ X: extraColumn }), /Dataset X row 0 has 13 values but declares 12 columns/);
  const raggedX = structuredClone(X);
  raggedX[5] = raggedX[5].slice(1);
  await assert.rejects(fit({ X: raggedX }), /Dataset X row 5 has 11 values but declares 12 columns/);
  await assert.rejects(fit({ X: X.slice(1) }), /Dataset X has 35 rows but declares 36/);
  await assert.rejects(fit({ X: [...X, X[0]] }), /Dataset X has 37 rows but declares 36/);

  const fitted = await fit({});
  assert.throws(() => fitted.predict({ X: shared.x_test.map((row) => [...row, 0]), rows: shared.x_test.length, cols: 12 }),
    /Dataset X row 0 has 13 values but declares 12 columns/);
  fitted.dispose();
});

test('the exported recipe is the one the states attest (R14)', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const recipe = structuredClone(pythonTrained.regression.envelope.recipe);
  const fitted = await N4mRolePipeline.fit(recipe, { ...matrix(pythonTrained.x_train), y: pythonTrained.regression.y_train }, { methods });
  recipe.pipeline.at(-1).params.n_components = 1;
  fitted.recipe.pipeline.at(-1).params.n_components = 1;
  const text = JSON.stringify(fitted);
  assert.deepEqual(JSON.parse(text).recipe, pythonTrained.regression.envelope.recipe);
  const replayed = await N4mRolePipeline.fromJSON(text, { methods });
  assert.deepEqual(replayed.predict(matrix(pythonTrained.x_test)), fitted.predict(matrix(pythonTrained.x_test)));
  fitted.dispose();
  replayed.dispose();
});

test('named fit inputs reach the Methods role through fit and retrain', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const recipe = { pipeline: [{ class: 'n4m:models.regularized.weighted_pls', params: { n_components: 2 } }] };
  const dataset = { ...matrix(shared.x_train), y: shared.y_train };
  const heldOut = matrix(shared.x_test);
  const sampleWeight = dataset.X.map((_, sample) => sample === 0 ? 50 : 1);
  const weighted = { ...dataset, fitInputs: { sampleWeight } };
  const baseline = await N4mRolePipeline.fit(recipe, dataset, { methods });
  const fitted = await N4mRolePipeline.fit(recipe, weighted, { methods });
  const refitted = await baseline.retrain(weighted, { methods });
  try {
    assert.notDeepEqual(fitted.predict(heldOut), baseline.predict(heldOut));
    assert.deepEqual(refitted.predict(heldOut), fitted.predict(heldOut));
    await assert.rejects(N4mRolePipeline.fit(recipe, {
      ...dataset, fitInputs: { sampleWeight: sampleWeight.slice(1) },
    }, { methods }), /sampleWeight must have length/);
  } finally {
    baseline.dispose();
    fitted.dispose();
    refitted.dispose();
  }
});

// Typed spectra: a synthetic 6 x 8 grid on 1000..1070 nm. The expected output axes are test
// oracles only; Core reads them from Methods state.
const spectralAxis = Array.from({ length: 8 }, (_, j) => 1000 + 10 * j);
const spectra = (overrides = {}) => ({
  sampleIds: Array.from({ length: 6 }, (_, i) => `s${i}`),
  X: Array.from({ length: 6 }, (_, i) => spectralAxis.map((_, j) => Math.sin((i * 8 + j) * 0.37) + j / 10)),
  axis: spectralAxis,
  axisUnit: 'nm',
  y: [0, 1, 2, 3, 4, 5],
  ...overrides,
});
const ridgeStep = { class: 'n4m:models.regularized.ridge', params: { alpha: 0.125 } };
const resampler = { class: 'n4m:preprocessing.resampling.resampler', params: { target_wavelengths: [1005, 1015, 1025, 1045] } };
const toWavenumber = { class: 'n4m:preprocessing.resampling.axis_unit_conversion', params: { source_unit: 'nm', target_unit: 'cm-1' } };
const splice = { class: 'n4m:preprocessing.signal_conversion.splice_correction', params: { splices: [1035], method: 'additive' } };

// True when this Methods build publishes the spectral coordinate fit-result entries.
function publishesFitAxis(methods) {
  const pipeline = methods.RolePipeline.fromSteps([resampler, ridgeStep]);
  try {
    const { X, y } = spectra();
    pipeline.fit({ data: Float64Array.from(X.flat()), rows: 6, cols: 8 }, y, { axis: Float64Array.from(spectralAxis) });
    const estimator = methods.NativeEstimator.fromN4me(pipeline.exportStates()[0].n4me);
    try {
      return estimator.fitResult()?.fit_axis !== undefined;
    } finally {
      estimator.dispose();
    }
  } finally {
    pipeline.dispose();
  }
}

test('typed spectra refuse non-binary64 values and ambiguous sample identities', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const recipe = { pipeline: ['n4m:preprocessing.scatter.snv', ridgeStep] };
  const base = spectra();
  const fit = (overrides) => N4mRolePipeline.fitSpectra(recipe, { ...base, ...overrides }, { methods });
  await assert.rejects(fit({ sampleIds: ['a', 'a', 'b', 'c', 'd', 'e'] }), /sample ID "a" is duplicated/);
  await assert.rejects(fit({ sampleIds: base.sampleIds.slice(1) }), /spectra X has 6 rows for 5 sample IDs/);
  await assert.rejects(fit({ sampleIds: ['', ...base.sampleIds.slice(1)] }), /not a non-empty string/);
  await assert.rejects(fit({ X: base.X.map((row, i) => (i === 2 ? row.map(String) : row)) }), /spectra X\[2\]\[0\] is not a number/);
  await assert.rejects(fit({ X: Float32Array.from(base.X.flat()) }), /Float64Array or an array of numbers/);
  await assert.rejects(fit({ axis: spectralAxis.map((value, j) => (j === 3 ? Number.NaN : value)) }), /one finite axis value/);
  await assert.rejects(fit({ axisUnit: '' }), /axisUnit/);
  await assert.rejects(fit({ fitInputs: { axis: spectralAxis } }), /fitInputs\.axis is refused/);

  const fitted = await fit({});
  try {
    // Column-aligned SNV keeps the fit axis and unit, and the rows keep their IDs in order.
    const heldOut = { ...base, sampleIds: [...base.sampleIds].reverse() };
    const out = fitted.transformSpectra(heldOut);
    assert.deepEqual(out.sampleIds, heldOut.sampleIds);
    assert.deepEqual(Array.from(out.axis), spectralAxis);
    assert.equal(out.axisUnit, 'nm');
    assert.deepEqual(out.axisSteps, [{ step: 0, methodId: 'preprocessing.scatter.snv', basis: 'column_aligned', fitAxisVerified: false, fitAxisCoverage: null }]);
    const untyped = fitted.pipeline.transform({ data: Float64Array.from(base.X.flat()), rows: 6, cols: 8 });
    assert.deepEqual(out.X, Float64Array.from(untyped.data));
    assert.throws(() => fitted.transformSpectra({ ...base, axisUnit: 'cm-1' }), /fitted axis and unit/);
    assert.throws(() => fitted.transformSpectra({ ...base, axis: spectralAxis.map((v) => v + 1) }), /fitted axis and unit/);
    // A restored column-aligned recipe has no Methods axis fact: typed output is refused, untyped is kept.
    const restored = await N4mRolePipeline.fromJSON(JSON.stringify(fitted), { methods });
    try {
      assert.throws(() => restored.transformSpectra(base), /no recorded fit axis.*do not prove every output axis value or the output axis unit/);
      assert.deepEqual(restored.pipeline.transform({ data: Float64Array.from(base.X.flat()), rows: 6, cols: 8 }).data, untyped.data);
    } finally {
      restored.dispose();
    }
  } finally {
    fitted.dispose();
  }
});

test('typed spectra take their output axis and unit from Methods state', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const base = spectra();
  // Runtime capability probes: one-state export (RolePipeline.exportState), then the fit-result contract.
  if (typeof methods.RolePipeline.prototype.exportState !== 'function') {
    for (const step of [resampler, toWavenumber, splice]) {
      await assert.rejects(N4mRolePipeline.fitSpectra({ pipeline: [step, ridgeStep] }, base, { methods }),
        /this Methods build has no RolePipeline\.exportState/);
    }
    return;
  }
  if (!publishesFitAxis(methods)) {
    for (const step of [resampler, toWavenumber, splice]) {
      await assert.rejects(N4mRolePipeline.fitSpectra({ pipeline: [step, ridgeStep] }, base, { methods }),
        /takes the axis fit input but its fitted state publishes no fit_axis/);
    }
    return;
  }
  const cropped = { class: 'n4m:preprocessing.resampling.resampler',
    params: { target_wavelengths: [1015, 1025, 1045], use_crop: true, crop_min: 1010, crop_max: 1050 } };
  const fitted = {};
  for (const [name, step] of Object.entries({ resampler, cropped, toWavenumber, splice })) {
    fitted[name] = await N4mRolePipeline.fitSpectra({ pipeline: [step, ridgeStep] }, base, { methods });
  }
  const restored = {};
  for (const [name, pipeline] of Object.entries(fitted)) {
    restored[name] = await N4mRolePipeline.fromJSON(JSON.stringify(pipeline), { methods });
  }
  try {
    const grid = fitted.resampler.transformSpectra(base);
    assert.deepEqual(Array.from(grid.axis), [1005, 1015, 1025, 1045]);
    assert.equal(grid.axisUnit, 'nm');
    assert.deepEqual(grid.axisSteps.map((step) => [step.basis, step.fitAxisCoverage]), [['owner_fit_result', 'all_columns']]);
    assert.equal(grid.cols, 4);
    // A crop keeps a subset of the fit axis: only those columns are verified, the grid is the owner's.
    const crop = fitted.cropped.transformSpectra(base);
    assert.deepEqual(Array.from(crop.axis), [1015, 1025, 1045]);
    assert.deepEqual(crop.axisSteps.map((step) => [step.basis, step.fitAxisCoverage]), [['owner_fit_result', 'partial']]);
    const outsideCrop = { ...base, axis: spectralAxis.map((v, j) => (j === 0 ? v - 0.5 : v)) };
    assert.deepEqual(restored.cropped.pipeline.transform({ data: Float64Array.from(base.X.flat()), rows: 6, cols: 8 }).data,
      fitted.cropped.pipeline.transform({ data: Float64Array.from(base.X.flat()), rows: 6, cols: 8 }).data);
    assert.throws(() => fitted.cropped.transformSpectra(outsideCrop), /fitted axis and unit/);

    const wavenumbers = fitted.toWavenumber.transformSpectra(base);
    assert.equal(wavenumbers.axisUnit, 'cm-1');
    assert.deepEqual(Array.from(wavenumbers.axis), [...spectralAxis].reverse().map((nm) => 1e7 / nm));
    const spliced = fitted.splice.transformSpectra(base);
    assert.deepEqual(spliced.axisSteps, [{
      step: 0, methodId: 'preprocessing.signal_conversion.splice_correction', basis: 'column_aligned',
      fitAxisVerified: true, fitAxisCoverage: 'all_columns',
    }]);

    // Cold replay without retraining: the unit conversion states its fit unit and output unit.
    const cold = restored.toWavenumber.transformSpectra(base);
    assert.deepEqual(cold, wavenumbers);
    assert.throws(() => restored.toWavenumber.transformSpectra({ ...base, axisUnit: 'cm-1' }), /requires axis unit nm, the axis is in cm-1/);
    assert.throws(() => restored.toWavenumber.transformSpectra({ ...base, axis: spectralAxis.map((v, j) => (j === 0 ? v + 0.5 : v)) }),
      /differs from the fit_axis/);
    // The resampler and splice states keep their fit axis but no unit: the restored typed route refuses to relabel.
    for (const name of ['resampler', 'cropped', 'splice']) {
      assert.throws(() => restored[name].transformSpectra(base), /do not prove the output axis unit; .*does not relabel/);
      const X = { data: Float64Array.from(base.X.flat()), rows: 6, cols: 8 };
      assert.deepEqual(restored[name].pipeline.transform(X).data, fitted[name].pipeline.transform(X).data);
    }
    // Deliberately mismatched fit: the conversion requires nm.
    await assert.rejects(N4mRolePipeline.fitSpectra({ pipeline: [toWavenumber, ridgeStep] }, { ...base, axisUnit: 'cm-1' }, { methods }),
      /requires axis unit nm, the axis is in cm-1/);
    // A discretizer outputs bin codes: no axis.
    await assert.rejects(N4mRolePipeline.fitSpectra({
      pipeline: [{ class: 'n4m:preprocessing.resampling.kbins_discretizer', params: {} }, ridgeStep],
    }, base, { methods }), /neither reports column_aligned nor publishes the output axis/);
  } finally {
    Object.values(fitted).forEach((pipeline) => pipeline.dispose());
    Object.values(restored).forEach((pipeline) => pipeline.dispose());
  }
});

test('typed spectra export only the state they read', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  if (typeof methods.RolePipeline.prototype.exportState !== 'function' || !publishesFitAxis(methods)) {
    t.skip('this Methods build lacks RolePipeline.exportState or the spectral coordinate contract');
    return;
  }
  const base = spectra();
  const recipe = { pipeline: [resampler, { class: 'n4m:models.pls.kernel', params: { n_components: 1 } }] };
  const fitted = await N4mRolePipeline.fitSpectra(recipe, base, { methods });
  // The envelope transport predates typed spectra: fromJSON exports every state (training rows
  // included) to digest them. The typed metadata read afterwards exports state 0 alone.
  const restored = await N4mRolePipeline.fromJSON(JSON.stringify(fitted.toJSON({ allowTrainingRows: true })), { methods });
  try {
    const exported = [];
    const exportState = restored.pipeline.exportState.bind(restored.pipeline);
    restored.pipeline.exportState = (index, options) => {
      exported.push([index, options.allowTrainingRows]);
      return exportState(index, options);
    };
    restored.pipeline.exportStates = () => assert.fail('every state was exported');
    assert.throws(() => restored.transformSpectra(base), /do not prove the output axis unit/);
    assert.throws(() => restored.transformSpectra(base), /do not prove the output axis unit/);
    assert.deepEqual(exported, [[0, false]]); // the resampler state, once (cached), without the training-row opt-in
  } finally {
    restored.dispose();
    fitted.dispose();
  }
});

test('typed spectra refuse the holes of sparse arrays', () => {
  const base = { sampleIds: ['a', 'b'], axis: [1, 2, 3], axisUnit: 'nm' };
  // eslint-disable-next-line no-sparse-arrays
  const sparseRow = [1, , 3];
  assert.throws(() => checkSpectra({ ...base, X: [[1, 2, 3], sparseRow] }), /X\[1\]\[1\] is not a number \(got a hole of a sparse array\)/);
  assert.throws(() => checkSpectra({ ...base, X: [[1, 2, 3], [4, undefined, 6]] }), /X\[1\]\[1\] is not a number \(got undefined\)/);
  // eslint-disable-next-line no-sparse-arrays
  assert.throws(() => checkSpectra({ ...base, X: [, [1, 2, 3]] }), /X row 0 is not an array of numbers \(got a hole of a sparse array\)/);
  // eslint-disable-next-line no-sparse-arrays
  assert.throws(() => checkSpectra({ ...base, X: [1, 2, 3, 4, , 6] }), /X\[4\] is not a number \(got a hole of a sparse array\)/);
  // eslint-disable-next-line no-sparse-arrays
  assert.throws(() => checkSpectra({ ...base, X: [1, 2, 3, 4, 5, 6], axis: [1, , 3] }), /axis\[1\] is not a number \(got a hole/);
  // eslint-disable-next-line no-sparse-arrays
  assert.throws(() => checkSpectra({ ...base, X: [1, 2, 3, 4, 5, 6], sampleIds: ['a', , 'c'].slice(0, 2) }), /sample ID undefined/);
  assert.throws(() => checkSpectra({ ...base, X: [[1, 2, 3], [4, null, 6]] }), /got null/);
  const exact = checkSpectra({ ...base, X: [[0.1, -0, 2 ** -1074], [1e308, 5e-324, 3]] });
  assert.deepEqual(Array.from(exact.X), [0.1, -0, 2 ** -1074, 1e308, 5e-324, 3]);
  assert.ok(Object.is(exact.X[1], -0));
});

test('partial fit-axis columns prove only the coordinates Methods states', () => {
  const manifest = new Map([
    ['crop', { inputs: { axis: 'required' } }],
    ['aligned', { inputs: { axis: 'required' } }],
  ]);
  const terminal = { methodId: 'terminal', role: 'regressor', stateIndex: 1, nFeaturesIn: 0, nFeaturesOut: 1 };
  const axis = Float64Array.from([10, 20, 30, 40]);
  const walk = (step, coordinates) => walkSpectralAxis([step, { ...terminal, nFeaturesIn: step.nFeaturesOut }], manifest,
    () => coordinates, axis, 'nm');
  // An aligned step that declares a unit on two of four columns: the unit is proven, the passed-through axis is not.
  const partial = walk({ methodId: 'aligned', role: 'transformer', stateIndex: 0, nFeaturesIn: 4, nFeaturesOut: 4, columnAligned: true },
    { fitAxis: { values: Float64Array.from([20, 30]), columns: [1, 2] }, fitAxisUnit: 'nm' });
  assert.deepEqual([partial.axisProven, partial.unitProven, partial.axisSteps[0].fitAxisCoverage], [false, true, 'partial']);
  const full = walk({ methodId: 'aligned', role: 'transformer', stateIndex: 0, nFeaturesIn: 4, nFeaturesOut: 4, columnAligned: true },
    { fitAxis: { values: axis, columns: [0, 1, 2, 3] }, fitAxisUnit: 'nm' });
  assert.deepEqual([full.axisProven, full.unitProven, full.axisSteps[0].fitAxisCoverage], [true, true, 'all_columns']);
  // A crop that publishes its own output axis proves that axis; the unverified columns are dropped.
  const crop = walk({ methodId: 'crop', role: 'transformer', stateIndex: 0, nFeaturesIn: 4, nFeaturesOut: 2, columnAligned: false },
    { fitAxis: { values: Float64Array.from([20, 30]), columns: [1, 2] }, axis: Float64Array.from([25, 30]) });
  assert.deepEqual([crop.axisProven, crop.unitProven, Array.from(crop.axis)], [true, false, [25, 30]]);
  // The unverified columns are not checked (valid crop), the verified ones exactly.
  assert.doesNotThrow(() => walkSpectralAxis([{ methodId: 'crop', role: 'transformer', stateIndex: 0, nFeaturesIn: 4, nFeaturesOut: 2 },
    terminal], manifest, () => ({ fitAxis: { values: Float64Array.from([20, 30]), columns: [1, 2] }, axis: Float64Array.from([25, 30]) }),
  Float64Array.from([-1, 20, 30, 99]), 'nm'));
  assert.throws(() => walkSpectralAxis([{ methodId: 'crop', role: 'transformer', stateIndex: 0, nFeaturesIn: 4, nFeaturesOut: 2 },
    terminal], manifest, () => ({ fitAxis: { values: Float64Array.from([20, 30]), columns: [1, 2] }, axis: Float64Array.from([25, 30]) }),
  Float64Array.from([10, 20, 31, 40]), 'nm'), /differs from the fit_axis/);
});

// Calibration retention (Methods ABI 2.27): the keep mask of the very fit, by fit sample ID.
const retentionSpectra = (order = (i) => i) => {
  const n = 30;
  const rows = Array.from({ length: n }, (_, k) => order(k));
  return {
    sampleIds: rows.map((i) => `cal-${i}`),
    X: rows.map((i) => spectralAxis.map((_, j) => Math.sin((i * 8 + j) * 0.37) + j / 10)),
    axis: spectralAxis,
    axisUnit: 'nm',
    // Calibration rows 4 and 17 carry planted target outliers.
    y: rows.map((i) => (i === 4 ? 80 : i === 17 ? -90 : i / 10)),
  };
};
const yOutlier = { class: 'n4m:filters.y_outlier', params: {} };

test('calibration retention is the Methods fit keep mask, mapped to the fit sample IDs', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  if (typeof methods.RolePipeline.prototype.fitKeepMask !== 'function') {
    const message = 'the Methods JS/WASM build predates the ABI 2.27 fit keep mask';
    if (process.env.NIRS4ALL_CORE_REQUIRE_METHODS_PARITY === '1') throw new Error(message);
    t.skip(message);
    return;
  }
  const base = retentionSpectra();
  const retention = await N4mRolePipeline.fitSpectra({ pipeline: [yOutlier] }, base, { methods });
  const withModel = await N4mRolePipeline.fitSpectra({ pipeline: [yOutlier, ridgeStep] }, base, { methods });
  try {
    const result = retention.calibrationRetention();
    assert.equal(result.name, 'calibration-keep-mask');
    assert.equal(result.inputPartition, 'fit');
    assert.deepEqual(result.sampleIds, base.sampleIds);
    assert.equal(result.values.length, 30);
    assert.deepEqual(result.retainedIds, base.sampleIds.filter((id) => id !== 'cal-4' && id !== 'cal-17'));
    // The same filter in front of a model keeps the same rows.
    assert.deepEqual(withModel.calibrationRetention(), result);

    // Identity, not position: refitting on permuted rows keeps the same IDs.
    const reversed = await N4mRolePipeline.fitSpectra({ pipeline: [yOutlier] }, retentionSpectra((k) => 29 - k), { methods });
    try {
      const again = reversed.calibrationRetention();
      const byId = (r) => Object.fromEntries(r.sampleIds.map((id, i) => [id, r.values[i]]));
      assert.deepEqual(byId(again), byId(result));
      assert.deepEqual([...again.retainedIds].sort(), [...result.retainedIds].sort());
      assert.notDeepEqual(again.values, result.values);
    } finally {
      reversed.dispose();
    }

    // The mask covers the fit rows only: held-out rows never join it, and a fit on fewer rows
    // reports exactly those rows.
    const heldOut = new Set(['cal-0', 'cal-1', 'cal-2', 'cal-3']);
    const subset = {
      ...base,
      sampleIds: base.sampleIds.filter((id) => !heldOut.has(id)),
      X: base.X.filter((_, i) => !heldOut.has(base.sampleIds[i])),
      y: base.y.filter((_, i) => !heldOut.has(base.sampleIds[i])),
    };
    const scoped = await N4mRolePipeline.fitSpectra({ pipeline: [yOutlier] }, subset, { methods });
    try {
      const own = scoped.calibrationRetention();
      assert.deepEqual(own.sampleIds, subset.sampleIds);
      assert.ok(own.retainedIds.every((id) => !heldOut.has(id)));
    } finally {
      scoped.dispose();
    }

    // A retention recipe has no model, input width, envelope or predict-time operation.
    assert.throws(() => retention.nFeatures, /sample filters only/);
    assert.throws(() => retention.toJSON(), /sample filters only/);
    assert.throws(() => JSON.stringify(retention), /sample filters only/);
    assert.throws(() => retention.transformSpectra(base), /sample filters only|unsupported/i);
    assert.throws(() => retention.predict(matrix(base.X)), /sample filters only|unsupported/i);

    // No fit sample IDs, no calibration retention: an untyped fit and a restored envelope.
    const untyped = await N4mRolePipeline.fit({ pipeline: [yOutlier, ridgeStep] }, { ...matrix(base.X), y: base.y }, { methods });
    try {
      assert.throws(() => untyped.calibrationRetention(), /fit sample IDs/);
      const restored = await N4mRolePipeline.fromJSON(JSON.stringify(withModel), { methods });
      try {
        assert.throws(() => restored.calibrationRetention(), /fit sample IDs/);
      } finally {
        restored.dispose();
      }
    } finally {
      untyped.dispose();
    }
  } finally {
    retention.dispose();
    withModel.dispose();
  }
});

test('the composite sample filter runs as a role recipe step', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  if (typeof methods.RolePipeline.prototype.fitKeepMask !== 'function') {
    t.skip('the Methods JS/WASM build predates the ABI 2.27 composite filter role');
    return;
  }
  const base = retentionSpectra();
  base.X[9] = base.X[9].map((value) => value * 40);
  const composite = { class: 'n4m:filters.composite', params: { with_quality: false, leverage_threshold_multiplier: 2 } };
  const leverage = { class: 'n4m:filters.high_leverage', params: { threshold_multiplier: 2 } };
  const a = await N4mRolePipeline.fitSpectra({ pipeline: [composite] }, base, { methods });
  const b = await N4mRolePipeline.fitSpectra({ pipeline: [leverage] }, base, { methods });
  try {
    assert.deepEqual(a.calibrationRetention(), b.calibrationRetention());
    assert.ok(!a.calibrationRetention().retainedIds.includes('cal-9'));
  } finally {
    a.dispose();
    b.dispose();
  }
});

// Methods ABI 2.28: the measured d of each row, keyed by sample ID, reaches EPO at fit and at
// transform; a projection (LVSE / GCU spectral encoding) gives typed component scores.
const measured = (spectra) => ({
  externalParameter: {
    sampleIds: [...spectra.sampleIds],
    values: spectra.sampleIds.map((id) => {
      const k = Number(id.split('-').at(-1));
      return 0.2 + 0.03 * k - 0.001 * k * k;
    }),
  },
});
const heldOutSpectra = (order) => {
  const rows = retentionSpectra(order);
  return { sampleIds: rows.sampleIds.map((id) => id.replace('cal', 'ev')), X: rows.X, axis: rows.axis, axisUnit: rows.axisUnit };
};

test('external parameter reaches EPO by sample ID; projections give component scores', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  const abi = methods.abiVersion();
  if (!(abi[0] === 2 && abi[1] >= 28)) {
    const message = 'the Methods JS/WASM build predates the ABI 2.28 external parameter';
    if (process.env.NIRS4ALL_CORE_REQUIRE_METHODS_PARITY === '1') throw new Error(message);
    t.skip(message);
    return;
  }
  const epo = { class: 'n4m:preprocessing.orthogonalization.epo', params: { scale: true } };
  const fit = { ...retentionSpectra(), rowInputs: undefined };
  fit.rowInputs = measured(fit);
  const evaluate = heldOutSpectra((k) => (k * 7) % 30);
  const fitted = await N4mRolePipeline.fitSpectra({ pipeline: [epo, ridgeStep] }, fit, { methods });
  try {
    const out = fitted.transformSpectra({ ...evaluate, rowInputs: measured(evaluate) });
    assert.deepEqual(out.sampleIds, evaluate.sampleIds);
    assert.deepEqual(Array.from(out.axis), evaluate.axis);

    // The same Methods pipeline called directly with the same d.
    const direct = methods.RolePipeline.fromSteps([epo, ridgeStep].map((s) => ({ class: s.class, params: s.params })));
    try {
      direct.fit({ data: Float64Array.from(fit.X.flat()), rows: 30, cols: spectralAxis.length }, fit.y,
        { externalParameter: fit.rowInputs.externalParameter.values });
      const expected = direct.transform({ data: Float64Array.from(evaluate.X.flat()), rows: 30, cols: spectralAxis.length },
        undefined, { externalParameter: measured(evaluate).externalParameter.values });
      assert.deepEqual(Array.from(out.X), Array.from(expected.data));
      const noOperand = direct.transform({ data: Float64Array.from(evaluate.X.flat()), rows: 30, cols: spectralAxis.length });
      assert.deepEqual(fitted.transformSpectra(evaluate).X, noOperand.data);
    } finally {
      direct.dispose();
    }
    const invalid = measured(evaluate);
    invalid.externalParameter.values[0] = NaN;
    assert.throws(() => fitted.transformSpectra({ ...evaluate, rowInputs: invalid }), /finite/);

    // Held-out alignment: reversed rows (and their d) give the same values by ID.
    const reversed = heldOutSpectra((k) => (((29 - k) * 7) % 30));
    const again = fitted.transformSpectra({ ...reversed, rowInputs: measured(reversed) });
    const byId = (r) => Object.fromEntries(r.sampleIds.map((id, i) => [id, Array.from(r.X.subarray(i * r.cols, (i + 1) * r.cols))]));
    assert.deepEqual(byId(again), byId(out));

    // A d keyed by other IDs, or in another order, is refused, never reordered.
    const misaligned = measured(evaluate);
    misaligned.externalParameter.sampleIds.reverse();
    assert.throws(() => fitted.transformSpectra({ ...evaluate, rowInputs: misaligned }), /not aligned/);
    await assert.rejects(N4mRolePipeline.fitSpectra({ pipeline: [epo, ridgeStep] }, { ...fit, rowInputs: measured(evaluate) }, { methods }),
      /not aligned/);
    await assert.rejects(N4mRolePipeline.fitSpectra({ pipeline: [epo, ridgeStep] },
      { ...fit, rowInputs: undefined, fitInputs: { externalParameter: fit.rowInputs.externalParameter.values } }, { methods }),
    /requires an identified operand/);
    // Methods refuses the input when no step takes it.
    const snv = { class: 'n4m:preprocessing.scatter.snv', params: {} };
    await assert.rejects(N4mRolePipeline.fitSpectra({ pipeline: [snv, ridgeStep] }, fit, { methods }), /not used by any step/);
    // EPO is column-aligned: spectra, not component scores.
    assert.throws(() => fitted.componentScores(evaluate), /column-aligned/);
  } finally {
    fitted.dispose();
  }

  for (const [params, options] of [
    [{ kind: 'lvse', width: 4, rank: 2 }, { kind: 'lvse', width: 4, rank: 2 }],
    [{ kind: 'gcu', rank: 1, max_iter: 100, tol: 1e-8 }, { kind: 'gcu', rank: 1, maxIter: 100, tolerance: 1e-8 }],
  ]) {
    const encoding = { class: 'n4m:preprocessing.feature_selection.spectral_encoding', params };
    const base = retentionSpectra();
    await assert.rejects(N4mRolePipeline.fitSpectra({ pipeline: [encoding, ridgeStep] }, base, { methods }),
      /neither reports column_aligned/);
    const model = await N4mRolePipeline.fitSpectra({ pipeline: [encoding, ridgeStep] }, base,
      { methods, output: 'component_scores' });
    const encoder = new methods.SpectralEncoder(options).fit({ data: Float64Array.from(base.X.flat()), rows: 30, cols: spectralAxis.length });
    try {
      const scores = model.componentScores(evaluate);
      const standalone = encoder.transform({ data: Float64Array.from(evaluate.X.flat()), rows: 30, cols: spectralAxis.length });
      assert.equal(scores.name, 'component_scores');
      assert.deepEqual(scores.sampleIds, evaluate.sampleIds);
      assert.deepEqual(Array.from(scores.values), Array.from(standalone.data));
      assert.deepEqual(Array.from(scores.axis), Array.from({ length: standalone.cols }, (_, j) => j + 1));
      assert.equal(scores.axisUnit, 'component index');
      // Not spectra on an axis: transformSpectra refuses the projection.
      assert.throws(() => model.transformSpectra(evaluate));
      const restored = await N4mRolePipeline.fromJSON(JSON.stringify(model), { methods });
      try {
        assert.throws(() => restored.componentScores(evaluate), /recorded by fitSpectra/);
      } finally {
        restored.dispose();
      }
    } finally {
      encoder.dispose();
      model.dispose();
    }
  }
});

test('a cell is read as its number, and refused when it has none', async (t) => {
  const methods = await loadMethods(t); if (!methods) return;
  const X = Array.from({ length: 8 }, (_, i) => [Math.sin(i), Math.cos(2 * i), i / 7]);
  const y = X.map((row) => 2 * row[0] - row[2]);
  const recipe = { pipeline: [{ class: 'n4m:models.regularized.ridge', params: { alpha: 0.1 } }] };
  const model = await N4mRolePipeline.fit(recipe, { ...matrix(X), y }, { methods });
  for (const cell of [null, undefined, '', ' ', 'n/a', 'NaN']) {
    const rows = structuredClone(X); rows[1][2] = cell;
    const text = /cell .* not a number/;
    assert.throws(() => model.predict(matrix(rows)), text);
    assert.throws(() => model.predict({ X: rows.flat(), rows: 8, cols: 3 }), text);
    await assert.rejects(N4mRolePipeline.fit(recipe, { ...matrix(rows), y }, { methods }), text);
    const target = y.with(1, cell);
    await assert.rejects(N4mRolePipeline.fit(recipe, { ...matrix(X), y: target }, { methods }), text);
    await assert.rejects(N4mRolePipeline.fit(recipe, { ...matrix(X), y: target.map((value) => [value]) }, { methods }), text);
  }
  const binary = (cell) => X.map((row, i) => [row[0], row[1], cell(i % 2)]);
  const fitted = async (rows, target) => (await N4mRolePipeline.fit(recipe, { ...matrix(rows), y: target }, { methods })).predict(matrix(X)).data;
  for (const cell of [Boolean, BigInt, String]) {
    assert.deepEqual(await fitted(binary(cell), y), await fitted(binary(Number), y));
    assert.deepEqual(await fitted(X, y.map((_, i) => cell(i % 2))), await fitted(X, y.map((_, i) => i % 2)));
  }
  const written = X.map((row) => row.map(String));
  assert.deepEqual(await fitted(written, y.map(String)), await fitted(X, y));
  // A BigInt that no double holds becomes the nearest one, as the same number written as text.
  assert.deepEqual(await fitted(X.with(1, [0, 1, 2n ** 53n + 1n]), y), await fitted(X.with(1, [0, 1, 2 ** 53]), y));
  // Only a final classifier takes labels: a supervised transformer reads responses.
  const supervised = { pipeline: [{ class: 'n4m:preprocessing.orthogonalization.osc' }] };
  await assert.rejects(N4mRolePipeline.fit(supervised, { ...matrix(X), y: y.with(1, '') }, { methods }), /cell 1 .* not a number/);
  const epo = (differences) => ({ pipeline: [{ class: 'n4m:preprocessing.orthogonalization.epo', params: differences ? { differences } : {} }] });
  const labels = X.map((_, i) => (i % 2 ? 'ripe' : 'green')), groups = X.map((_, i) => i % 3);
  await assert.rejects(N4mRolePipeline.fit(epo(), { ...matrix(X), y: labels }, { methods }), /cell 0 .* not a number/);
  // A target that no step reads has no effect, whatever it holds.
  const output = async (recipe, dataset) => (await N4mRolePipeline.fit(recipe, { ...matrix(X), ...dataset }, { methods }))
    .pipeline.transform({ data: Float64Array.from(X.flat()), rows: 8, cols: 3 });
  const snv = { pipeline: [{ class: 'n4m:preprocessing.scatter.snv' }] };
  for (const y of [labels, labels.map((label) => [label]), labels.with(1, null)]) {
    assert.deepEqual(await output(snv, { y }), await output(snv, {}));
  }
  assert.deepEqual(await output(epo('groups'), { y: labels, fitInputs: { groups } }), await output(epo('groups'), { fitInputs: { groups } }));
  // JSON writes NaN as null, and null means "use the default penalty".
  for (const alpha of [NaN, Infinity]) {
    const bad = { pipeline: [{ class: 'n4m:models.regularized.ridge', params: { alpha } }] };
    await assert.rejects(N4mRolePipeline.fit(bad, { ...matrix(X), y }, { methods }), /finite JSON numbers/);
  }
});

test('a model fitted with a seed above 2^53 is saved and read again', async (t) => {
  const methods = await loadMethods(t); if (!methods) return;
  const X = Array.from({ length: 12 }, (_, i) => [Math.sin(i), Math.cos(2 * i), i / 7]);
  const y = X.map((row) => 2 * row[0] - row[2]);
  for (const seed of [2 ** 60, 2 ** 53 + 2]) {
    const recipe = { pipeline: [{ class: 'n4m:models.ensembles.bagging_pls', params: { seed } }] };
    const model = await N4mRolePipeline.fit(recipe, { ...matrix(X), y }, { methods });
    const loaded = await N4mRolePipeline.fromJSON(JSON.stringify(model.toJSON()), { methods });
    assert.deepEqual(loaded.predict(matrix(X)), model.predict(matrix(X)));
  }
});

test('an exported recipe keeps integers beyond 2^53', async (t) => {
  const methods = await loadMethods(t); if (!methods) return;
  const X = Array.from({ length: 12 }, (_, i) => [Math.sin(i), Math.cos(2 * i), i / 7]);
  const y = X.map((row) => 2 * row[0] - row[2]);
  const recipe = { pipeline: [{ class: 'n4m:models.ensembles.bagging_pls', params: { seed: 9007199254740991 } }] };
  const text = JSON.stringify((await N4mRolePipeline.fit(recipe, { ...matrix(X), y }, { methods })).toJSON());
  // Read as a double, ...993 rounds to ...992: the refusal has to name the integer in the file.
  await assert.rejects(N4mRolePipeline.fromJSON(text.replaceAll('9007199254740991', '9007199254740993'), { methods }),
    /9007199254740991 in the state but 9007199254740993 in the recipe/);
});

test('an envelope of 1.10 names its values and retrains as 1.10', async (t) => {
  const methods = await loadMethods(t);
  if (!methods) return;
  // Written and refitted by the published release 1.10.
  const written = new URL('../../rust/nirs4all/tests/parity/', import.meta.url);
  const load = (path) => JSON.parse(readFileSync(new URL(path, written), 'utf8'));
  const published = load('fixtures/portable_roles_v8_published_1_10.json');
  const refits = load('expected/portable_roles_v8_published_1_10_refit.json');
  const heldOut = matrix(published.x_test);
  const flat = { ...heldOut, data: Float64Array.from(published.x_test.flat()) };
  const former = {
    robust_pls: { huber_k: 1.345, max_irls_iter: 5, preset: 'chemometrics_1_4_4', centring: 'column_median' },
    sparse_pls_da: { classifier: 'indicator' },
    lw_pls: { n_neighbors: 12, lambda_in_similarity: 0 },
  };
  for (const [name, params] of Object.entries(former)) {
    const { envelope: stored, predictions } = published.cases[name];
    const classifier = name === 'sparse_pls_da';
    const y = classifier ? refits.labels_train : refits.y_train;
    const output = (model) => Array.from(classifier
      ? model.pipeline.decisionFunction(flat).data : model.predict(heldOut).data);

    const model = await N4mRolePipeline.fromJSON(JSON.stringify(stored), { methods });
    if (classifier) assert.deepEqual(model.predict(heldOut).labels, predictions);
    else assert.ok(maxAbsDiff(output(model), predictions) <= 1e-9, name);
    assert.deepEqual(model.recipe.pipeline[0].params, params, name);

    const again = await model.retrain({ ...matrix(refits.x_train), y }, { methods });
    const difference = maxAbsDiff(output(again), refits.predictions[name]);
    t.diagnostic(`${name}: retrain vs 1.10 ${difference}`);
    assert.ok(difference <= 1e-9, `${name}: ${difference}`);

    // A model of this release keeps the text of its recipe.
    const text = await N4mRolePipeline.fit(stored.recipe, { ...matrix(refits.x_train), y }, { methods });
    const reloaded = await N4mRolePipeline.fromJSON(JSON.stringify(text.toJSON({ allowTrainingRows: true })), { methods });
    assert.deepEqual(reloaded.recipe, stored.recipe);
    for (const each of [model, again, text, reloaded]) each.dispose();
  }
  // A value that the recipe names is never replaced.
  const contradiction = structuredClone(published.cases.robust_pls.envelope);
  contradiction.recipe.pipeline[0] = { class: 'n4m:models.regularized.robust_pls', params: { max_irls_iter: 30 } };
  await assert.rejects(N4mRolePipeline.fromJSON(contradiction, { methods }), /'max_irls_iter' is 5 in the state but 30 in the recipe/);
});
