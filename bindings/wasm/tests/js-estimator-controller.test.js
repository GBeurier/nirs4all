import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import * as dagMl from 'dag-ml-wasm';
import {
  createDagMlNodeResult,
  createAsyncJsEstimatorController,
  createJsEstimatorController,
  createN4mModelController,
  createRandomForestController,
} from '../src/index.js';
import { requireMethodsArtifact } from './methods-artifact.js';

dagMl.initSync({ module: readFileSync(fileURLToPath(
  new URL('../node_modules/dag-ml-wasm/dag_ml_wasm_bg.wasm', import.meta.url),
)) });

const ids = Array.from({ length: 12 }, (_, index) => `s${index}`);
const X = ids.map((_, index) => [index, index % 3]);
const y = ids.map((_, index) => 2 * index + (index % 3));

function fixture() {
  const foldSet = JSON.parse(dagMl.kfold_split_json(
    JSON.stringify({ n_splits: 3, shuffle: true, seed: 42 }),
    JSON.stringify(ids),
    'outer',
  ));
  const artifact = JSON.parse(dagMl.compile_pipeline_dsl_artifact_json(JSON.stringify({
    id: 'test-js-controller',
    pipeline: [{ sources: ['x'] }, { split: { type: 'KFold', n_splits: 3 } },
      { model: 'RandomForest', params: { n_estimators: 12 } }],
    root_seed: 42,
  })));
  artifact.campaign_template.split_invocation.fold_set = foldSet;
  return { foldSet, artifact };
}

function planFor(controller, artifact) {
  const manifest = JSON.stringify([controller.manifest]);
  const plan = dagMl.build_execution_plan_json('plan:js-test', JSON.stringify(artifact.graph),
    JSON.stringify(artifact.campaign_template), manifest);
  return { plan, manifest };
}

function execute(controller, plan, manifest, phase) {
  return JSON.parse(dagMl.execute_execution_plan_phase_json(plan, manifest, 'run:js-test',
    42, phase, controller.invoke));
}

test('generic JS estimator follows native DAG-ML folds, phases and exact seed', () => {
  const { foldSet, artifact } = fixture();
  const fitCohorts = [];
  const seeds = [];
  const controller = createJsEstimatorController({
    dagMl, controllerId: 'controller:js.test', foldSet,
    dataset: { sampleIds: ids, X, y },
    createEstimator({ exactSeed }) {
      seeds.push(exactSeed);
      return {
        fit(rows, targets) {
          fitCohorts.push(rows.map((row) => row[0]));
          this.mean = targets.reduce((sum, value) => sum + value, 0) / targets.length;
        },
        predict(rows) { return rows.map(() => this.mean); },
      };
    },
  });
  const { plan, manifest } = planFor(controller, artifact);
  const cv = execute(controller, plan, manifest, 'FIT_CV');
  assert.equal(cv.length, 3);
  for (let index = 0; index < cv.length; index++) {
    const result = cv[index];
    const fold = foldSet.folds.find((entry) => entry.fold_id === result.lineage.fold_id);
    assert.deepEqual(result.predictions[0].sample_ids, fold.validation_sample_ids);
    assert.deepEqual(fitCohorts[index], fold.train_sample_ids.map((id) => Number(id.slice(1))));
    assert.equal(result.predictions[0].partition, 'validation');
    assert.equal(typeof seeds[index], 'string');
    assert.match(seeds[index], /^\d+$/);
  }
  assert.deepEqual(new Set(cv.flatMap((result) => result.predictions[0].sample_ids)), new Set(ids));
  execute(controller, plan, manifest, 'REFIT');
  assert.deepEqual(fitCohorts.at(-1), foldSet.sample_ids.map((id) => Number(id.slice(1))));
  controller.setPredictionDataset({ sampleIds: ['future:0'], X: [[15, 0]] });
  const prediction = execute(controller, plan, manifest, 'PREDICT')[0].predictions[0];
  assert.deepEqual(prediction.sample_ids, ['future:0']);
  assert.equal(prediction.values[0][0], y.reduce((sum, value) => sum + value, 0) / y.length);
  assert.equal(prediction.partition, 'final');
});

test('async host controller awaits fit and predict without leaking validation rows', async () => {
  const { foldSet } = fixture();
  const trainedRows = [];
  const controllerId = 'controller:js.async-test';
  const controller = createAsyncJsEstimatorController({
    dagMl, controllerId, foldSet, dataset: { sampleIds: ids, X, y },
    createEstimator() {
      return {
        async fit(rows, targets) {
          await Promise.resolve();
          trainedRows.push(rows.map((row) => row[0]));
          this.mean = targets.reduce((sum, value) => sum + value, 0) / targets.length;
        },
        async predict(rows) {
          await Promise.resolve();
          return rows.map(() => this.mean);
        },
        async toJSON() { return { mean: this.mean }; },
      };
    },
    async restoreEstimator(model) {
      return { async predict(rows) { return rows.map(() => model.mean); } };
    },
  });
  const fold = foldSet.folds[0];
  const task = { phase: 'FIT_CV', run_id: 'run:async-test', fold_id: fold.fold_id,
    variant_id: 'base', branch_path: [], node_plan: {
      node_id: 'model:async-test', controller_id: controllerId,
      controller_version: '1.0.0', params: {}, params_fingerprint: 'test',
    } };
  const result = JSON.parse(await controller.invokeAsync(controllerId, JSON.stringify(task), '42'));
  assert.deepEqual(trainedRows[0], fold.train_sample_ids.map((id) => Number(id.slice(1))));
  assert.deepEqual(result.predictions[0].sample_ids, fold.validation_sample_ids);
  assert.equal(result.predictions[0].values.length, fold.validation_sample_ids.length);
  await controller.fitFull();
  const future = { sampleIds: ['future'], X: [[15, 0]] };
  const expected = await controller.predict(future);
  const restored = createAsyncJsEstimatorController({
    dagMl, controllerId, foldSet, dataset: { sampleIds: ids, X, y },
    createEstimator: () => { throw new Error('restored controller must not train'); },
    restoreEstimator: async (model) => ({ async predict(rows) { return rows.map(() => model.mean); } }),
  });
  await restored.importModel(await controller.exportModel());
  assert.deepEqual(await restored.predict(future), expected);
});

test('random forest regression is reproducible and its model reloads', async () => {
  const { foldSet, artifact } = fixture();
  const options = { dagMl, foldSet, dataset: { sampleIds: ids, X, y } };
  const first = await createRandomForestController(options);
  const second = await createRandomForestController(options);
  const a = planFor(first, artifact);
  const b = planFor(second, artifact);
  const cvA = execute(first, a.plan, a.manifest, 'FIT_CV');
  const cvB = execute(second, b.plan, b.manifest, 'FIT_CV');
  assert.deepEqual(cvA.map((result) => result.predictions), cvB.map((result) => result.predictions));
  execute(first, a.plan, a.manifest, 'REFIT');
  const future = { sampleIds: ['f0', 'f1'], X: [[3, 0], [9, 0]] };
  const prediction = first.predict(future);
  assert.equal(prediction.length, 2);
  assert.ok(prediction.every(Number.isFinite));
  second.importModel(JSON.parse(JSON.stringify(first.exportModel())));
  assert.deepEqual(second.predict(future), prediction);
  assert.throws(() => second.predict({ sampleIds: ['f'], X: [[1]] }), /feature count/);
});

test('a random forest of few trees fits when every tree uses some row', async () => {
  const { foldSet } = fixture();
  const controller = await createRandomForestController({ dagMl, foldSet, dataset: { sampleIds: ids, X, y } });
  controller.fitFull({ n_estimators: 1 }, '42');
  assert.ok(controller.predict({ sampleIds: ['f0'], X: [[3, 0]] }).every(Number.isFinite));
});

test('random forest classification yields numeric class predictions', async () => {
  const { foldSet } = fixture();
  const controller = await createRandomForestController({
    dagMl, foldSet, task: 'classification',
    dataset: { sampleIds: ids, X, y: ids.map((_, index) => Number(index >= 6)) },
  });
  controller.fitFull({ n_estimators: 8 }, '123456789123456789');
  const result = controller.predict({ sampleIds: ['f0', 'f1'], X: [[0, 0], [11, 2]] });
  assert.ok(result.every((value) => value === 0 || value === 1));
});

test('n4m controller preserves direct Methods WASM model predictions per DAG-ML fold', async (t) => {
  const artifactPath = requireMethodsArtifact(t);
  if (!artifactPath) return;
  const methods = await import(artifactPath.indexUrl.href);
  await methods.loadModule();
  const { foldSet, artifact } = fixture();
  const controller = createN4mModelController({
    dagMl, methods, modelType: 'PLSRegression', foldSet,
    dataset: { sampleIds: ids, X, y },
  });
  const { plan, manifest } = planFor(controller, artifact);
  const results = execute(controller, plan, manifest, 'FIT_CV');
  for (const result of results) {
    const fold = foldSet.folds.find((entry) => entry.fold_id === result.lineage.fold_id);
    const train = fold.train_sample_ids.map((id) => Number(id.slice(1)));
    const validation = fold.validation_sample_ids.map((id) => Number(id.slice(1)));
    const matrix = (indices) => ({
      data: Float64Array.from(indices.flatMap((index) => X[index])),
      rows: indices.length, cols: X[0].length,
    });
    const direct = methods.fitModel('PLSRegression', matrix(train), {
      data: Float64Array.from(train.map((index) => y[index])), rows: train.length, cols: 1,
    }, 1, []);
    const expected = methods.predictModel(direct, matrix(validation));
    const actual = result.predictions[0].values.map((row) => row[0]);
    assert.ok(actual.every((value, index) => Math.abs(value - expected.data[index]) < 1e-12));
  }
  execute(controller, plan, manifest, 'REFIT');
  const restored = createN4mModelController({
    dagMl, methods, modelType: 'PLSRegression', foldSet,
    dataset: { sampleIds: ids, X, y },
  });
  restored.importModel(JSON.parse(JSON.stringify(controller.exportModel())));
  assert.deepEqual(restored.predict({ sampleIds: ['future'], X: [[13, 1]] }),
    controller.predict({ sampleIds: ['future'], X: [[13, 1]] }));
});

test('rejects a FoldSet that does not match the dataset', () => {
  const { foldSet } = fixture();
  assert.throws(() => createJsEstimatorController({
    dagMl, controllerId: 'controller:js.test',
    dataset: { sampleIds: ids.slice(1), X: X.slice(1), y: y.slice(1) },
    foldSet, createEstimator: () => ({}),
  }), /sample IDs must exactly match/);
});

test('shared NodeResult helper leaves the seed for native DAG-ML injection', () => {
  const task = {
    node_plan: { node_id: 'model:0', controller_id: 'controller:js.test',
      controller_version: '1.0.0', params_fingerprint: 'fingerprint' },
    run_id: 'run:0', phase: 'FIT_CV', variant_id: 'variant:base',
    fold_id: 'fold0', branch_path: [],
  };
  const result = createDagMlNodeResult(task, {
    sampleIds: ['s1'], values: [[1.5]], targetNames: ['y'],
  });
  assert.equal(result.lineage.seed, null);
  assert.deepEqual(result.predictions[0].sample_ids, ['s1']);
});

test('the final model learns the rows that the folds name, and a warning counts the others', async (t) => {
  const { foldSet } = fixture();
  const dropped = new Set(['s3', 's7']);
  for (const fold of foldSet.folds) {
    fold.train_sample_ids = fold.train_sample_ids.filter((id) => !dropped.has(id));
    fold.validation_sample_ids = fold.validation_sample_ids.filter((id) => !dropped.has(id));
  }
  const named = foldSet.sample_ids.filter((id) => !dropped.has(id)).map((id) => ids.indexOf(id));
  const warn = t.mock.method(console, 'warn', () => {});
  for (const create of [createJsEstimatorController, createAsyncJsEstimatorController]) {
    warn.mock.resetCalls();
    const cohorts = [];
    const controller = create({
      dagMl, controllerId: 'controller:js.named', foldSet, dataset: { sampleIds: ids, X, y },
      createEstimator: () => ({
        fit(rows) { cohorts.push(rows.map((row) => row[0])); },
        predict: (rows) => rows.map(() => 0),
      }),
    });
    await controller.fitFull();
    assert.deepEqual(cohorts, [named]);
    assert.equal(warn.mock.callCount(), 1);
    assert.match(warn.mock.calls[0].arguments[0], /^2 of 12 training rows are in no fold/);
  }
  const complete = fixture().foldSet;
  warn.mock.resetCalls();
  createJsEstimatorController({ dagMl, controllerId: 'controller:js.named', foldSet: complete,
    dataset: { sampleIds: ids, X, y }, createEstimator: () => ({}) });
  assert.equal(warn.mock.callCount(), 0);
});

test('an error of the estimator is an operator failure, a misuse of it is not', () => {
  const { foldSet, artifact } = fixture();
  const cases = [
    [{ fit() { throw new RangeError('3 trees for 2 rows'); }, predict() {} }, 'operator_failure', /3 trees/],
    [{ fit() {}, predict() { throw new Error('singular'); } }, 'operator_failure', /singular/],
    [{ fit() {}, predict: (rows) => rows.map((_, row) => (row ? 1 : NaN)) }, 'operator_failure',
      /non-finite predictions in 1 of 4 rows/],
    [{ fit() {}, predict: () => [1] }, undefined, /one finite number per sample/],
    [{ fit() {} }, undefined, /must expose/],
  ];
  for (const [estimator, code, text] of cases) {
    const controller = createJsEstimatorController({
      dagMl, controllerId: 'controller:js.test', foldSet, dataset: { sampleIds: ids, X, y },
      createEstimator: () => estimator, restoreEstimator: () => estimator,
    });
    const { plan, manifest } = planFor(controller, artifact);
    const errors = [];
    const invoke = (...args) => {
      try {
        return controller.invoke(...args);
      } catch (error) {
        errors.push(error);
        throw error;
      }
    };
    assert.throws(() => execute({ invoke }, plan, manifest, 'FIT_CV'));
    assert.equal(errors[0].code, code);
    assert.match(errors[0].message, text);
  }
});
