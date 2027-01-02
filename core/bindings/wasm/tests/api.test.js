import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import * as sdk from '../src/index.js';

const { functions: api, objects } = JSON.parse(readFileSync(new URL('../../../conformance/api.yaml', import.meta.url)));

const typesOf = (name) => readFileSync(new URL(`../src/${name}.d.ts`, import.meta.url), 'utf8');

test('public calls and fields follow the Core table', () => {
  for (const [name, spec] of Object.entries(api)) {
    assert.equal(typeof sdk[name], 'function', name);
    const args = sdk[name].toString().match(/^[^(]*\(([^)]*)\)/)[1];
    assert.equal(args, spec.javascript ?? spec.arguments.map(arg => arg.split(':')[0]).join(', '), name);
  }
  assert.deepEqual(Object.keys(sdk.operator('n4m:preprocessing.scatter.snv')), api.operator.fields);
  assert.deepEqual(Object.keys(sdk.session()).sort(), api.session.fields.toSorted());
  const types = typesOf('index') + typesOf('results');
  for (const [name, keys] of [['DatasetOptions', api.dataset.javascript_options], ['RunOptions', api.run.javascript_options],
    ['ExplainOptions', api.explain.arguments.slice(2).map(arg => arg.split(':')[0])],
    ['ExpandOptions', api.expand_recipe.arguments.slice(1).map(arg => arg.split(':')[0])],
    ['PredictOptions', api.predict.arguments.slice(2).map(arg => arg.split(':')[0])],
    ['PredictionsOptions', api.predictions.arguments.slice(1).map(arg => arg.split(':')[0])]]) {
    const body = types.split('interface ' + name + ' ')[1].split('}')[0].replace(/\/\*[\s\S]*?\*\//g, '');
    assert.deepEqual([...body.matchAll(/(?:^|[;{])\s*(\w+)\??:/g)].map(match => match[1]), keys, name);
  }
  const rows = types.match(/interface DatasetRows \{([^}]+)\}/)[1];
  assert.deepEqual([...rows.matchAll(/(\w+):/g)].map(match => match[1]), api.rows.fields);
});

/** Files of results that keep the questions, and answer each one with one model. */
function recording() {
  const asked = [], best = { models: [{ id: 'm' }], effective: 'm' };
  const handle = {
    transformed: [], drawn: [],
    ask(question) {
      asked.push(JSON.parse(JSON.stringify(question)));
      const record = { ...best, valid: true, checks: [], steps: [], value: 1, warnings: [] };
      return Promise.resolve({ tables: [new sdk.Table('fake', 0, {})], record, text: '', files: [{ name: 'f', bytes: new Uint8Array() }] });
    },
  };
  return { asked, results: new sdk.Results(handle, { facts: { warnings: [], notices: [], runs: [] }, best }) };
}

const COUNTING = ['score_on', 'average_scans'];
const wordOf = (argument) => argument.split(':')[0];
const isOptional = (argument) => argument.includes('=');

/** What a user gives for each argument. */
function example(argument) {
  const name = wordOf(argument);
  if (name === 'path') return 'made.csv';
  return ['conditions', 'options'].includes(name) ? { colour: 'red' } : `given ${name}`;
}

/** The question that the table promises for these arguments. */
function promised({ select, ask }, given) {
  const filled = Object.entries(select ?? ask).flatMap(([field, from]) => {
    if (['what', 'op'].includes(field)) return [[field, from]];
    if (field === 'metric') return [];
    const [name] = [from].flat(), value = given[name];
    return value === undefined ? [] : [[field, Array.isArray(from) ? [value] : value]];
  });
  return Object.fromEntries(filled);
}

test('each method of an object asks the question of the Core table', async () => {
  sdk.use_wasm({});
  try {
    for (const kind of ['Results', 'Models', 'Model', 'Predictions']) {
      for (const [name, method] of Object.entries(objects[kind].methods)) {
        // One model and its predictions count their scores as a selection of models does.
        const spec = COUNTING.includes(name) ? { ...method, select: objects.Models.methods[name].select } : method;
        if (!spec.ask && !spec.select || name === 'save') continue;
        // A page writes no picture.
        const all = method.arguments.filter((argument) => wordOf(argument) !== 'file'), required = all.filter((argument) => !isOptional(argument));
        for (const used of [required, all]) {
          const { asked, results } = recording();
          const object = { Results: results, Models: results.models, Model: results.best, Predictions: results.best.predictions() }[kind];
          const given = Object.fromEntries(used.map((argument) => [wordOf(argument), example(argument)]));
          const ordered = used.map((argument) => given[wordOf(argument)]), { options, ...words } = given;
          const calls = [ordered];
          // The arguments with a value of Core also have their names.
          if (used.length && !object[name].length) calls.push([given]);
          if (name === 'chart') calls.splice(0, 2, [words.name, ...options ? [options] : []]);
          for (const call of calls) {
            asked.length = 0;
            const answer = object[name](...call);
            if (spec.select) { if (name !== 'get') await answer.text(); } else await answer;
            await answer;
            const { ask, select } = asked.at(-1), found = spec.select ? select.at(-1) : ask;
            if (found.what === 'chart' && !options) delete found.options;
            assert.deepEqual(found, promised(spec, given), `${kind}.${name}`);
          }
        }
      }
    }
    const { asked, results } = recording();
    for (const [name, question] of Object.entries(objects.Results.questions)) {
      // These four come with the answer of `run`.
      if (['best', 'warnings', 'notices', 'random_state'].includes(name)) continue;
      await results[name];
      assert.deepEqual(asked.at(-1).ask, question, name);
    }
    await results.models.save('made.csv', 'report', { caption: 'c', label: 'l', digits: 2, vocabulary: 'ml' });
    assert.deepEqual(asked.at(-1).ask, { what: 'save', content: { what: 'report', vocabulary: 'ml' }, format: 'csv', caption: 'c', label: 'l', digits: 2 });
    await results.best.predictions().save('made.csv', 'wide', 2);
    assert.deepEqual(asked.at(-1).ask, { what: 'save', content: { what: 'predictions', layout: 'wide' }, format: 'csv', digits: 2 });
  } finally { sdk.use_wasm(false); }
});

test('the objects have the methods, the arguments and the properties of the Core table', () => {
  const { results } = recording(), types = typesOf('index') + typesOf('results');
  const instances = { Results: results, Models: results.models, Model: results.best, Predictions: results.best.predictions(), Workspace: new sdk.Workspace('w', 'id', 1) };
  assert.deepEqual(Object.keys(objects).sort(), Object.keys(instances).sort());
  for (const [kind, { properties, methods }] of Object.entries(objects)) {
    const object = instances[kind];
    for (const name of Object.keys(properties)) {
      assert.ok(name in object, `${kind}.${name}`);
      assert.match(types, new RegExp(`\\b${name}\\??:`), name);
    }
    for (const [name, { arguments: given, ask, select, languages }] of Object.entries(methods)) {
      if (languages && !languages.includes('javascript')) continue;
      assert.equal(typeof object[name], 'function', `${kind}.${name}`);
      assert.match(types, new RegExp(`\\b${name}\\(`), name);
      if (ask || select || COUNTING.includes(name)) continue; // The questions show these arguments.
      const source = object[name].toString(), [, head] = source.match(/^[^(]*\(([^)]*)\)/);
      const first = head.split(', ').filter((word) => word && word !== '...given'), rest = source.match(/named\(\[([^\]]+)\]/)?.[1] ?? '';
      assert.deepEqual([...first, ...[...rest.matchAll(/'(\w+)'/g)].map(([, word]) => word)], given.map(wordOf), `${kind}.${name}`);
    }
  }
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
