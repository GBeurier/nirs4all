import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import * as sdk from '../src/index.js';

const { functions: api } = JSON.parse(readFileSync(new URL('../../../conformance/api.yaml', import.meta.url)));

test('public calls and fields follow the Core table', () => {
  for (const [name, spec] of Object.entries(api)) {
    assert.equal(typeof sdk[name], 'function', name);
    const args = sdk[name].toString().match(/^[^(]*\(([^)]*)\)/)[1];
    assert.equal(args, spec.javascript ?? spec.arguments.map(arg => arg.split(':')[0]).join(', '), name);
  }
  assert.deepEqual(Object.keys(sdk.operator('n4m:preprocessing.scatter.snv')), api.operator.fields);
  assert.deepEqual(Object.keys(sdk.session()).sort(), api.session.fields.toSorted());
  const types = readFileSync(new URL('../src/index.d.ts', import.meta.url), 'utf8');
  for (const [name, keys] of [['DatasetOptions', api.dataset.javascript_options], ['RunOptions', api.run.javascript_options],
    ['ExplainOptions', api.explain.arguments.slice(2).map(arg => arg.split(':')[0])],
    ['ExpandOptions', api.expand_recipe.arguments.slice(1).map(arg => arg.split(':')[0])],
    ['Prediction', api.predict.javascript_fields]]) {
    const body = types.split('interface ' + name + ' ')[1].split('}')[0].replace(/\/\*[\s\S]*?\*\//g, '');
    assert.deepEqual([...body.matchAll(/(?:^|[;{])\s*(\w+)\??:/g)].map(match => match[1]), keys, name);
  }
  const rows = types.match(/interface DatasetRows \{([^}]+)\}/)[1];
  assert.deepEqual([...rows.matchAll(/(\w+):/g)].map(match => match[1]), api.rows.fields);
});

test('controller modules use the same spelling', async () => {
  for (const entry of ['host', 'classic-ml', 'methods/n4m-controller', 'methods/n4m-source-controller']) {
    const module = await import('nirs4all/' + entry);
    for (const name of Object.keys(module)) {
      if (/^[a-z]/.test(name)) assert.equal(name, name.toLowerCase(), entry);
    }
  }
});

test('bundlers can identify optional model libraries even when none are installed', () => {
  const host = readFileSync(new URL('../src/host.js', import.meta.url), 'utf8');
  const manifest = JSON.parse(readFileSync(new URL('../package.json', import.meta.url)));
  for (const [, name] of host.matchAll(/import\(['"](ml(?:-[\w-]+)?)['"]\)/g)) {
    assert.ok(manifest.peerDependencies[name], name);
    assert.equal(manifest.peerDependenciesMeta[name]?.optional, true, name);
    assert.equal(manifest.devDependencies[name], manifest.peerDependencies[name], name);
  }
});

test('packed arguments and their defaults follow the Core table', () => {
  const audit = readFileSync(new URL('../src/audit.js', import.meta.url), 'utf8');
  const auditKeys = [...audit.match(/const AUDIT = \[([^\]]+)\]/)[1].matchAll(/'(\w+)'/g)].map(match => match[1]);
  assert.deepEqual(auditKeys.toSorted(), api.robustness_report.arguments.slice(3).map(arg => arg.split(':')[0]).sort());
  for (const [name, first] of [['generate', 1], ['compare_preprocessings', 2], ['retrain', 2], ['calibrate', 2], ['calibrate_predictions', 3], ['robustness', 3]]) {
    const source = sdk[name].toString();
    const arguments_ = api[name].arguments.slice(first);
    const keys = arguments_.map(arg => arg.split(':')[0]);
    const options = source.match(/check_options\(options, \[([^\]]+)\]/)[1];
    const actual = [...options.matchAll(/'(\w+)'/g)].map(match => match[1]);
    if (options.includes('...AUDIT')) actual.push(...auditKeys);
    assert.deepEqual(actual.sort(), keys.sort(), name);
    if (name.startsWith('calibrate')) continue; // Core supplies the defaults of a calibration.
    for (const arg of arguments_) {
      const [key, value] = arg.split(/:\w+=/);
      if (value === 'null') continue;
      const defaults = ['generate', 'compare_preprocessings', 'retrain'].includes(name) ? source : audit;
      assert.ok(defaults.includes(key + ' = ' + value.replaceAll('"', "'")), name + '.' + key);
    }
  }
});

test('a target matrix needs the same columns in each row', async () => {
  for (const y of [[[1], [2, 100]], [[1, 100], [2]]]) {
    await assert.rejects(sdk.dataset([[1], [2]], y), /columns/);
  }
});
