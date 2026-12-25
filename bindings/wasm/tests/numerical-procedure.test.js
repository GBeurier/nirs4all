// The functions of the package that no other test calls with real data. Expected values are worked out by hand.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import {
  inspectOnnxLinear, N4mRolePipeline, predictOnnxLinear, runBrowserNumericalProcedure, writeOnnxLinear,
} from '../src/index.js';

const methods = await import('@nirs4all/methods').then(async module => { await module.loadModule(); return module; }, () => null);
const ort = await import('onnxruntime-web').catch(() => null);
const near = (actual, expected) => {
  assert.equal(actual.length, expected.length);
  actual.forEach((value, i) => assert.ok(Math.abs(value - expected[i]) < 1e-12, `${value} is not ${expected[i]}`));
};
// The rows are stored in another order than the requested one.
const source = { sample_ids: ['b', 'a', 'c'], x: [1, 2, 0, 4, 3, -1], cols: 2 };
const explain = model => ({ source, sample_ids: ['a', 'c'],
  operation: { method_id: 'diagnostics.explain.linear_shap', model, groups: null } });

test('linear SHAP values follow the requested samples', { skip: !methods && '@nirs4all/methods is not installed' }, async () => {
  // y = 2 x1 - 3 x2 + 1 with the reference (0.5, 1): each value is coefficient * (x - reference).
  const { sample_ids: ids, outputs } = await runBrowserNumericalProcedure(
    explain({ kind: 'affine', coefficients: [2, -3], intercept: [1], reference: [0.5, 1] }), { methods });
  assert.deepEqual(ids, ['a', 'c']);
  near(outputs.attributions, [-1, -9, 5, 6]);
  near(outputs.expected.data, [-1, -1]);
  near(outputs.predictions.data, [-11, 10]);
});

test('SHAP values of a fitted pipeline add up to its predictions', { skip: !methods && '@nirs4all/methods is not installed' }, async () => {
  const fitted = await N4mRolePipeline.fit({ pipeline: ['n4m:models.regularized.ridge'] },
    { X: [0, 0, 0, 1, 1, 0, 1, 1], rows: 4, cols: 2, y: [0, 1, 2, 6] }, { methods });
  try {
    const background = { sample_ids: ['b0', 'b1', 'b2', 'b3'], x: [0, 0, 0, 1, 1, 0, 1, 1], cols: 2 };
    const { outputs } = await runBrowserNumericalProcedure(explain({ kind: 'pipeline', fitted: fitted.toJSON(), background }), { methods });
    const { attributions: a, expected, predictions } = outputs;
    near([a[0] + a[1] + expected.data[0], a[2] + a[3] + expected.data[1]], predictions.data);
    near([...fitted.predict({ X: [0, 4, 3, -1], rows: 2, cols: 2 }).data], predictions.data);
  } finally { fitted.dispose(); }
});

test('a linear ONNX graph is written, inspected and predicted', { skip: !ort && 'onnxruntime-web is not installed' }, async () => {
  // y = x [[2, -1], [1, 3]] + (0.5, -1): the graph of the Rust test, made with scikit-learn.
  const rust = await readFile(new URL('../../rust/nirs4all/tests/n4a_onnx_linear.rs', import.meta.url), 'utf8');
  const graph = Buffer.from(rust.split('concat!(')[1].split('))')[0].match(/"[^"]*"/g).map(text => text.slice(1, -1)).join(''), 'base64');
  const names = { featureNames: ['signal', 'reference'], inputRepresentation: 'dense-f32' };
  const archive = await writeOnnxLinear(new Uint8Array(graph),
    { ...names, targetNames: ['response', 'calibration'], outputRepresentation: 'raw' });
  const facts = await inspectOnnxLinear(archive);
  assert.deepEqual([facts.feature_names, facts.target_names], [names.featureNames, ['response', 'calibration']]);
  ort.env.wasm.numThreads = 1;
  const input = { ...names, values: Float32Array.of(1, 2, 3, -1), shape: [2, 2], sampleIds: ['s12', 's2'] };
  const prediction = await predictOnnxLinear(archive, input, { ort });
  assert.deepEqual(prediction.sample_ids, ['s12', 's2']);
  assert.deepEqual([...prediction.values], [4.5, 4, 5.5, -7]);
  await assert.rejects(predictOnnxLinear(archive, { ...input, featureNames: ['reference', 'signal'] }, { ort }), /invalid_feature_order/);
});
