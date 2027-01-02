import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import * as dag_ml from 'dag-ml-wasm';
import {
  create_ml_js_controller, create_ml_js_estimator, create_ml_js_pca,
  create_scikit_js_async_controller, create_scikit_js_controller, create_scikit_js_estimator, load_ml_js, load_scikit_js,
} from 'nirs4all/classic-ml';

dag_ml.initSync({ module: readFileSync(fileURLToPath(
  new URL('../node_modules/dag-ml-wasm/dag_ml_wasm_bg.wasm', import.meta.url),
)) });

const sample_ids = Array.from({ length: 12 }, (_, index) => `s${index}`);
const X = sample_ids.map((_, index) => [index, index % 3]);
const y = sample_ids.map((_, index) => 2 * index + (index % 3));

function planFor(controller) {
  const fold_set = JSON.parse(dag_ml.kfold_split_json(
    JSON.stringify({ n_splits: 3, shuffle: true, seed: 42 }), JSON.stringify(sample_ids), 'outer',
  ));
  const artifact = JSON.parse(dag_ml.compile_pipeline_dsl_artifact_json(JSON.stringify({
    id: 'ml-adapters',
    pipeline: [{ sources: ['x'] }, { split: { type: 'KFold', n_splits: 3 } },
      { model: 'DecisionTree', params: {} }],
    root_seed: 42,
  })));
  artifact.campaign_template.split_invocation.fold_set = fold_set;
  const manifests = JSON.stringify([controller.manifest]);
  const plan = dag_ml.build_execution_plan_json('plan:ml-adapters', JSON.stringify(artifact.graph),
    JSON.stringify(artifact.campaign_template), manifests);
  return { fold_set, plan, manifests };
}

function execute(controller, plan, manifests, phase) {
  return JSON.parse(dag_ml.execute_execution_plan_phase_json(
    plan, manifests, 'run:ml-adapters', 42, phase, controller.invoke,
  ));
}

test('ml.js exposes sklearn-style fit/predict and PCA transform without local numerics', async () => {
  const ml = await load_ml_js();
  const tree = create_ml_js_estimator({ ml, estimator_name: 'DecisionTreeRegressor' });
  assert.deepEqual(tree.get_params(), {});
  tree.set_params({ minNumSamples: 1 }).fit(X, y);
  const predicted = tree.predict(X);
  assert.equal(predicted.length, X.length);
  assert.ok(predicted.every(Number.isFinite));
  const restored = create_ml_js_estimator({ ml, estimator_name: 'DecisionTreeRegressor' })
    .load(JSON.parse(JSON.stringify(tree.toJSON())));
  assert.deepEqual(restored.predict(X), predicted);

  const pca = create_ml_js_pca({ ml }).fit(X);
  const projection = pca.transform(X);
  assert.equal(projection.length, X.length);
  assert.equal(projection[0].length, X[0].length);
  assert.deepEqual(create_ml_js_pca({ ml }).load(JSON.parse(JSON.stringify(pca.toJSON()))).transform(X), projection);
  const recovered = pca.inverse_transform(projection);
  assert.ok(recovered.every((row, i) => row.every((value, j) => Math.abs(value - X[i][j]) < 1e-8)));
});

test('ml.js random forest regression and classification survive JSON round trips', async () => {
  const ml = await load_ml_js();
  const cases = [
    ['RandomForestRegressor', y, { nEstimators: 7, seed: 19, noOOB: true }],
    ['RandomForestClassifier', y.map((value) => Number(value > 11)), { nEstimators: 7, seed: 19, noOOB: true }],
    ['KNeighborsClassifier', y.map((value) => Number(value > 11)), { k: 3 }],
  ];
  for (const [estimator_name, target, params] of cases) {
    const model = create_ml_js_estimator({ ml, estimator_name, params }).fit(X, target);
    const predicted = model.predict(X);
    assert.equal(predicted.length, X.length);
    assert.ok(predicted.every(Number.isFinite));
    const restored = create_ml_js_estimator({ ml, estimator_name }).load(JSON.parse(JSON.stringify(model.toJSON())));
    assert.deepEqual(restored.predict(X), predicted, `${estimator_name} restore`);
    if (estimator_name === 'KNeighborsClassifier') {
      const artifact = structuredClone(model.toJSON());
      const workerRestored = create_ml_js_estimator({ ml, estimator_name }).load(artifact);
      assert.deepEqual(workerRestored.predict([[-1, 0], [13, 1]]), model.predict([[-1, 0], [13, 1]]));
      assert.doesNotThrow(() => JSON.stringify(artifact), 'loading must not add circular parent links');
    }
  }
});

test('ml.js random-forest probabilities are tree-vote shares in declared class order', async () => {
  const ml = await load_ml_js();
  const labels = y.map((value) => (value > 14 ? 2 : value > 8 ? 1 : 0));
  const model = create_ml_js_estimator({ ml, estimator_name: 'RandomForestClassifier',
    params: { nEstimators: 9, seed: 19, noOOB: true } }).fit(X, labels);
  const proba = model.predict_proba(X, [0, 1, 2]);
  assert.equal(proba.length, X.length);
  for (const row of proba) {
    assert.equal(row.length, 3);
    assert.ok(row.every((value) => value >= 0 && value <= 1));
    assert.ok(Math.abs(row.reduce((sum, value) => sum + value, 0) - 1) < 1e-12);
    assert.ok(row.every((value) => Number.isInteger(Math.round(value * 9)) && Math.abs(value * 9 - Math.round(value * 9)) < 1e-9));
  }
  // The declared order permutes the columns; the restored model gives the same shares.
  const reversed = model.predict_proba(X, [2, 1, 0]);
  assert.deepEqual(reversed, proba.map((row) => [...row].reverse()));
  const restored = create_ml_js_estimator({ ml, estimator_name: 'RandomForestClassifier' })
    .load(JSON.parse(JSON.stringify(model.toJSON())));
  assert.deepEqual(restored.predict_proba(X, [0, 1, 2]), proba);
  assert.throws(() => model.predict_proba(X, [0, 1]), /undeclared class/);
  assert.throws(() => model.predict_proba(X, [0, 0, 1]), /distinct/);
  assert.throws(() => create_ml_js_estimator({ ml, estimator_name: 'RandomForestRegressor' }).fit(X, y).predict_proba(X, [0, 1]), /RandomForestClassifier/);
});

test('ml.js classifiers survive worker structuredClone before new-sample prediction', async () => {
  const ml = await load_ml_js();
  const future = [[-1, 0], [13, 1]];
  for (const estimator_name of ['DecisionTreeClassifier', 'RandomForestClassifier']) {
    const model = create_ml_js_estimator({ ml, estimator_name,
      params: { nEstimators: 7, seed: 19, noOOB: true } })
      .fit(X, y.map((value) => Number(value > 11)));
    const expected = model.predict(future);
    const cloned = structuredClone(model.toJSON());
    const restored = create_ml_js_estimator({ ml, estimator_name }).load(cloned);
    assert.deepEqual(restored.predict(future), expected, `${estimator_name} worker transfer`);
    assert.deepEqual(create_ml_js_estimator({ ml, estimator_name })
      .load(JSON.parse(JSON.stringify(cloned))).predict(future), expected,
    `${estimator_name} worker transfer and JSON persistence`);
  }
});

test('ml.js tree controller uses native DAG-ML folds and serialized model', async () => {
  const ml = await load_ml_js();
  const fold_set = JSON.parse(dag_ml.kfold_split_json(
    JSON.stringify({ n_splits: 3, shuffle: true, seed: 42 }), JSON.stringify(sample_ids), 'outer',
  ));
  const controller = create_ml_js_controller({ ml, estimator_name: 'DecisionTreeRegressor',
    dag_ml, fold_set, dataset: { sample_ids, X, y } });
  assert.equal(typeof controller.then, 'undefined');
  const { plan, manifests } = planFor(controller);
  const cv = execute(controller, plan, manifests, 'FIT_CV');
  assert.equal(cv.length, 3);
  for (const result of cv) {
    const fold = fold_set.folds.find((entry) => entry.fold_id === result.lineage.fold_id);
    assert.deepEqual(result.predictions[0].sample_ids, fold.validation_sample_ids);
  }
  execute(controller, plan, manifests, 'REFIT');
  const next = { sample_ids: ['future'], X: [[5, 2]] };
  const expected = controller.predict(next);
  const restored = create_ml_js_controller({ ml, estimator_name: 'DecisionTreeRegressor',
    dag_ml, fold_set, dataset: { sample_ids, X, y } });
  restored.import_model(JSON.parse(JSON.stringify(controller.export_model())));
  assert.deepEqual(restored.predict(next), expected);
});

test('scikitjs loads with TensorFlow.js and preserves sync tree plus async linear model', async () => {
  const sk = await load_scikit_js();
  const tree = create_scikit_js_estimator({ scikit_js: sk, estimator_name: 'DecisionTreeRegressor' });
  assert.equal(typeof tree.fit(X, y)?.then, 'undefined');
  const predicted = tree.predict(X);
  assert.equal(predicted.length, X.length);
  assert.ok(predicted.every(Number.isFinite));
  const artifact = await tree.toJSON();
  const restored = await create_scikit_js_estimator({ scikit_js: sk, estimator_name: 'DecisionTreeRegressor' })
    .load(artifact);
  assert.deepEqual(restored.predict(X), predicted);

  const linear = create_scikit_js_estimator({ scikit_js: sk, estimator_name: 'LinearRegression' });
  const trained = linear.fit(X, y);
  assert.equal(typeof trained?.then, 'function');
  await trained;
  const linearPredictions = linear.predict(X);
  assert.equal(linearPredictions.length, X.length);
  assert.ok(linearPredictions.every(Number.isFinite));
});

test('scikitjs StandardScaler follows TransformerMixin-style fit/transform and reload', async () => {
  const sk = await load_scikit_js();
  const scaler = create_scikit_js_estimator({ scikit_js: sk, estimator_name: 'StandardScaler' });
  const transformed = scaler.fit_transform(X);
  assert.equal(transformed.length, X.length);
  assert.equal(transformed[0].length, X[0].length);
  for (let column = 0; column < X[0].length; column += 1) {
    const mean = transformed.reduce((sum, row) => sum + row[column], 0) / transformed.length;
    assert.ok(Math.abs(mean) < 1e-6);
  }
  const artifact = await scaler.toJSON();
  const restored = await create_scikit_js_estimator({ scikit_js: sk, estimator_name: 'StandardScaler' })
    .load(artifact);
  const again = restored.transform(X);
  assert.ok(again.every((row, i) => row.every((value, j) => Math.abs(value - transformed[i][j]) < 1e-6)));
});

test('scikitjs sync tree controller runs DAG-ML, while async classes are refused', async () => {
  const sk = await load_scikit_js();
  const fold_set = JSON.parse(dag_ml.kfold_split_json(
    JSON.stringify({ n_splits: 3, shuffle: true, seed: 42 }), JSON.stringify(sample_ids), 'outer',
  ));
  const options = { scikit_js: sk, dag_ml, fold_set, dataset: { sample_ids, X, y } };
  assert.throws(() => create_scikit_js_controller({ ...options, estimator_name: 'LinearRegression' }),
    /synchronous DAG-ML WASM callback/);
  const controller = create_scikit_js_controller({ ...options, estimator_name: 'DecisionTreeRegressor' });
  assert.equal(typeof controller.then, 'undefined');
  const { plan, manifests } = planFor(controller);
  const cv = execute(controller, plan, manifests, 'FIT_CV');
  assert.equal(cv.length, 3);
  execute(controller, plan, manifests, 'REFIT');
  assert.throws(() => controller.export_model(), /export_model_async/);
  const artifact = await controller.export_model_async();
  const restored = create_scikit_js_controller({ ...options, estimator_name: 'DecisionTreeRegressor' });
  assert.throws(() => restored.import_model(artifact), /import_model_async/);
  await restored.import_model_async(artifact);
  const future = { sample_ids: ['future'], X: [[9, 1]] };
  assert.deepEqual(restored.predict(future), controller.predict(future));
});

test('scikitjs async controller awaits fit, prediction, and model restoration', async () => {
  const sk = await load_scikit_js();
  const fold_set = JSON.parse(dag_ml.kfold_split_json(
    JSON.stringify({ n_splits: 3, shuffle: true, seed: 42 }), JSON.stringify(sample_ids), 'outer',
  ));
  const options = { scikit_js: sk, estimator_name: 'LinearRegression', dag_ml, fold_set,
    dataset: { sample_ids, X, y } };
  const controller = create_scikit_js_async_controller(options);
  const controller_id = controller.manifest.controller_id;
  const fold = fold_set.folds[0];
  const task = { phase: 'FIT_CV', run_id: 'run:async', fold_id: fold.fold_id,
    variant_id: 'base', branch_path: [], node_plan: {
      node_id: 'model:async', controller_id: controller_id,
      controller_version: '1.0.0', params: {}, params_fingerprint: 'test',
    } };
  const pendingFold = controller.invoke_async(controller_id, JSON.stringify(task), '42');
  assert.equal(typeof pendingFold.then, 'function');
  const foldResult = JSON.parse(await pendingFold);
  assert.deepEqual(foldResult.predictions[0].sample_ids, fold.validation_sample_ids);
  assert.equal(foldResult.predictions[0].values.length, fold.validation_sample_ids.length);
  assert.ok(foldResult.predictions[0].values.every(([value]) => Number.isFinite(value)));

  await controller.fit_full({}, '42');
  const future = { sample_ids: ['future'], X: [[13, 1]] };
  const expected = await controller.predict(future);
  const artifact = await controller.export_model();
  const restored = create_scikit_js_async_controller(options);
  await restored.import_model(JSON.parse(JSON.stringify(artifact)));
  assert.deepEqual(await restored.predict(future), expected);
  await assert.rejects(restored.predict({ sample_ids: ['wrong'], X: [[1]] }), /feature count/);
});

const methods = await import('@nirs4all/methods').catch(() => null);
test('page recipes reproduce the ml.js adapters on new samples after a saved model', { skip: !methods }, async () => {
  const n4a = await import('nirs4all');
  const ml = await load_ml_js(), labels = y.map((value) => Number(value > 11));
  const forest = { nEstimators: 7, seed: 19, noOOB: true }, future = [[-1, 0], [13, 1]];
  const cases = [
    ['ml-random-forest#RandomForestRegression', 'RandomForestRegressor', y, forest],
    ['ml-random-forest#RandomForestClassifier', 'RandomForestClassifier', labels, forest],
    ['ml-cart#DecisionTreeRegression', 'DecisionTreeRegressor', y, { minNumSamples: 1 }],
    ['ml-cart#DecisionTreeClassifier', 'DecisionTreeClassifier', labels, {}],
    ['ml-knn', 'KNeighborsClassifier', labels, { k: 3 }],
  ];
  n4a.use_wasm({ methods });
  try {
    for (const [name, estimator_name, target, params] of cases) {
      const expected = create_ml_js_estimator({ ml, estimator_name, params }).fit(X, target);
      const step = { model: n4a.operator(name, params) };
      if (name === 'ml-knn') step.allow_training_rows_in_artifact = true;
      const task_type = target === y ? 'regression' : 'classification';
      const run = await n4a.run([{ split: 'kfold', params: { n_splits: 3 } }, step], { X, y: target, task_type }, { random_state: 42 });
      const saved = await n4a.load_model(structuredClone(await n4a.export(run)));
      const found = await n4a.predict(saved, future);
      // Classes come back as their names.
      assert.deepEqual(Array.from(await found.predicted, Number), expected.predict(future), name);
      if (estimator_name === 'RandomForestClassifier') {
        const probabilities = await found.probabilities;
        assert.deepEqual(future.map((_, row) => ['0', '1'].map((label) => probabilities[label][row])), expected.predict_proba(future, [0, 1]));
      }
    }
    const pca = create_ml_js_pca({ ml }).fit(X);
    const tree = create_ml_js_estimator({ ml, estimator_name: 'DecisionTreeRegressor' }).fit(pca.transform(X), y);
    const run = await n4a.run([n4a.operator('ml-pca#PCA'), { model: n4a.operator('ml-cart#DecisionTreeRegression') }], { X, y }, { random_state: 42 });
    assert.deepEqual(Array.from(await (await n4a.predict(await n4a.export(run), future)).predicted), tree.predict(pca.transform(future)));
  } finally { n4a.use_wasm(false); }
});
