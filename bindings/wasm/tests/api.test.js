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
