// The final Ridge of a native stack in the browser. Expected values: Ridge of scikit-learn 1.9.1.
import assert from 'node:assert/strict';
import test from 'node:test';
import { bindOperations } from '../src/methods/browser-operations.mjs';

const methods = await import('@nirs4all/methods').then(async module => { await module.loadModule(); return module; }, () => null);

test('the final Ridge scales its inputs only when the plan does not forbid it', { skip: methods ? false : '@nirs4all/methods is not installed' }, () => {
  const x = { rows: 5, cols: 2, data: Float64Array.of(1, 10, 2, 30, 4, 20, 5, 50, 7, 40) };
  const y = { rows: 5, cols: 1, data: Float64Array.of(1, 3, 2, 6, 5) };
  const operations = bindOperations(methods, {}, {}, () => ({}));
  const predict = (scaleX) => {
    const model = operations('ridge', x, y, 2, scaleX);
    try { return Array.from(operations('predict', model, x).data); } finally { operations('destroy', model); }
  };
  const near = (actual, expected) => actual.forEach((value, i) => assert.ok(Math.abs(value - expected[i]) < 1e-12, `${value} is not ${expected[i]}`));
  near(predict(false), [0.7515843634310098, 3.2403526385141492, 2.2177009474807057, 5.906506870803789, 4.883855179770346]);
  const scaled = [1.269154289922671, 2.9989934945378662, 2.6910273720387874, 5.174395482999876, 4.866429360500797]; // each band divided by its standard deviation
  near(predict(undefined), scaled);
  near(predict(true), scaled);
});
