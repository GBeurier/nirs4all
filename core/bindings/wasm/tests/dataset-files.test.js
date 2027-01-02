import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { basename } from 'node:path';
import test, { afterEach } from 'node:test';
import * as n4a from '../src/index.js';

const path = name => fileURLToPath(new URL('../../../conformance/scenarios/data/' + name, import.meta.url));
const file = name => ({ name: basename(name), bytes: readFileSync(path(name)) });
const skip = !process.env.NIRS4ALL_CORE_CLI && 'needs NIRS4ALL_CORE_CLI';
afterEach(() => n4a.use_wasm(false));

test('a page reads a File, selects its target and edits its rows', { skip }, async () => {
  const name = 'one_table_6x4.csv', options = { target: 'moisture' };
  const expected = await n4a.dataset(path(name), null, options);
  n4a.use_wasm();
  const data = await n4a.dataset(new File([file(name).bytes], name), null, options);
  assert.deepEqual(data.toJSON(), expected.toJSON());
  const edited = await n4a.add_metadata_column(data, 'site', [1, 2, 1, 2, 1, 2]);
  assert.deepEqual((await n4a.rows(edited, { site: 2 })).position, [1, 3, 5]);
  assert.deepEqual((await n4a.y(edited)).flat(), [12.25, 13.5, 11.75, 14, 12.5, 13]);
});

test('a pair of selected files gives the same rows as a configuration', async () => {
  const files = [new File([file('leaves/x.csv').bytes], 'Xcal.csv'), new File([file('leaves/y.csv').bytes], 'Ycal.csv')];
  n4a.use_wasm();
  const pair = await n4a.dataset(files);
  const configured = await n4a.dataset({ train_x: 'Xcal.csv', train_y: 'Ycal.csv' }, null, { files });
  assert.deepEqual(pair.toJSON(), configured.toJSON());
  assert.deepEqual((await n4a.y(pair))[0], [-0.31]);
});

test('the names of two CSV files give their roles even with the target first', { skip }, async () => {
  const names = ['leaves/y.csv', 'leaves/x.csv'];
  const options = { name: 'leaves', metadata: { leaf: Array.from({ length: 18 }, (_, i) => i >> 1) },
    repetition: 'leaf', partition: { train: Array.from({ length: 16 }, (_, i) => i), test: [16, 17] } };
  const expected = await n4a.dataset(names.map(path), null, options);
  n4a.use_wasm();
  const data = await n4a.dataset(names.map(file), null, options);
  assert.deepEqual(data.toJSON(), expected.toJSON());
  assert.deepEqual((await n4a.rows(data, { partition: 'test' })).position, [16, 17]);
  assert.deepEqual((await n4a.x(data))[0], [-1.781, -1.449, -1.365, -0.279, -2.339]);
});

test('a configuration reads NumPy, MATLAB and CSV files by name', { skip }, async () => {
  const config = 'arrays/dataset.json', expected = await n4a.dataset(path(config));
  const files = ['train.npz', 'test.mat', 'train_ids.csv', 'test_ids.csv'].map(name => file('arrays/' + name));
  n4a.use_wasm();
  const data = await n4a.dataset(JSON.parse(file(config).bytes), null, { files });
  assert.deepEqual(data.toJSON(), expected.toJSON());
});

test('a configuration can mix a table with a file', async () => {
  n4a.use_wasm();
  const data = await n4a.dataset({ train_x: 'x.csv', train_y: { amount: Array(18).fill(3.5) } }, null, { files: [file('leaves/x.csv')] });
  assert.deepEqual((await n4a.y(data)).flat(), Array(18).fill(3.5));
});

for (const page of [false, true]) test('a ready record has rows on ' + (page ? 'a page' : 'Node'), { skip: !page && skip }, async () => {
  n4a.use_wasm(page);
  const record = JSON.parse(file('leaves.record.json').bytes);
  const data = await n4a.dataset(record);
  assert.deepEqual((await n4a.rows(data)).sample, record.dataset.sample_ids);
  assert.deepEqual(await n4a.x(data), record.dataset.sources[0].array.values);
  assert.deepEqual((await n4a.y(data)).flat(), record.dataset.y.values);
  assert.deepEqual(await n4a.bands(data), [1100, 1200, 1300, 1400, 1500]);
  assert.deepEqual((await n4a.add_metadata_column(data, 'site', Array(18).fill('a'))).toJSON().dataset.y, record.dataset.y);
});

test('a JCAMP spectrum has the same bands and numbers on Node and a page', { skip }, async () => {
  const name = 'spectrum.dx';
  const expected = await n4a.dataset(path(name));
  n4a.use_wasm();
  const data = await n4a.dataset(file(name));
  assert.deepEqual(data.toJSON(), expected.toJSON());
  assert.deepEqual(await n4a.x(data), [[0.125, 0.25, 0.75]]);
  assert.deepEqual(await n4a.bands(data, 'nm'), [1000, 1010, 1020]);
});

test('a saved record keeps copies and missing targets separate from measured values', async () => {
  n4a.use_wasm();
  const data = await n4a.dataset([[1], [2]], [[3, 4], [5, null]], { task_type: 'regression', sample_ids: ['a', 'b'] });
  const copies = await n4a.augment_samples(data, [[1.1], [2.1]], 'noise');
  const saved = await n4a.dataset(copies.record);
  assert.deepEqual((await n4a.rows(saved)).origin, ['a', 'b', 'a', 'b']);
  assert.deepEqual(await n4a.y(saved, undefined, false), [[3, 4], [5, null]]);
  const edited = await n4a.add_metadata(saved, { site: ['north', 'south'] });
  assert.deepEqual(edited.toJSON().copy_of, [null, null, 'a', 'b']);
});

for (const config of ['leaves/dataset.json', 'digits/held.yaml']) test('a page reads ' + config + ' and its neighbours', { skip }, async () => {
  const names = config.startsWith('leaves') ? ['x.csv', 'y.csv', 'scans.csv'] : ['held_x.csv', 'held_y.csv'];
  const files = [file(config), ...names.map(name => file(config.split('/')[0] + '/' + name))];
  const expected = await n4a.dataset(path(config)), summary = await n4a.dataset_summary(expected);
  n4a.use_wasm();
  const data = await n4a.dataset(basename(config), null, { files });
  assert.deepEqual(data.toJSON(), expected.toJSON());
  assert.deepEqual(await n4a.dataset_summary(data), summary);
});

test('missing and duplicate names do not silently select a table', async () => {
  n4a.use_wasm();
  const x = file('leaves/x.csv');
  await assert.rejects(n4a.dataset([x, x]), /Two files.*x.csv/);
  await assert.rejects(n4a.dataset({ train_x: 'missing.csv' }, null, { files: [x] }), /missing.csv/);
});

test('a saved table takes the order of its sample ids', async () => {
  n4a.use_wasm();
  const record = JSON.parse((await n4a.dataset([[1], [2]], null, { sample_ids: ['a', 'b'] })).record);
  record.dataset.sources[0].sample_ids.reverse();
  const saved = await n4a.dataset(record);
  assert.deepEqual(await n4a.x(saved), [[2], [1]]);
});
