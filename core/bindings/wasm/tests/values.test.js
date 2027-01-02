// Numbers, names, missing values and shapes on their way to Core.
import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import * as n4a from '../src/index.js';
import { exactJson, parseExact } from '../src/json.js';
import { Request } from '../src/core.js';
import { addDataset, newRows } from '../src/dataset.js';
import { recipeText } from '../src/recipe.js';

const recordOf = async (...given) => (await n4a.dataset(...given)).toJSON();
const skip = !process.env.NIRS4ALL_CORE_CLI && 'needs NIRS4ALL_CORE_CLI, the program of Core';
const refused = (given, message) => assert.rejects(n4a.dataset(...given), message);

test('no number loses a digit', () => {
  const special = [0, Number.MIN_VALUE, Number.MAX_VALUE, Math.PI, 1 / 3, 0.1, 2 ** 53, 1e-300];
  assert.deepEqual(JSON.parse(exactJson(special)), special);
  assert.equal(exactJson(parseExact('[18446744073709551615,9007199254740993,1.5]')), '[18446744073709551615,9007199254740993,1.5]');
  assert.throws(() => exactJson(2 ** 60, true), /Unsafe integer/);
  assert.throws(() => exactJson([Infinity]), /finite/);
});

test('rows come from lists, typed arrays and one block', { skip }, async () => {
  const lists = (await n4a.dataset([[1, 2], [3, 4]])).record;
  assert.equal((await n4a.dataset([Float32Array.of(1, 2), Float64Array.of(3, 4)])).record, lists);
  assert.equal((await n4a.dataset({ data: Float64Array.of(1, 2, 3, 4), rows: 2, cols: 2 })).record, lists);
  assert.equal((await n4a.dataset([[1n, 2], [3, 4]])).record, lists);
  assert.deepEqual((await recordOf([[1e17, 2 ** 60]], [2 ** 62])).dataset.sources[0].array.values, [[1e17, 2 ** 60]]);
  await refused([[[1, 2], [3]]], /2 columns in its first row and 1/);
  await refused([[1, 2]], /one sample/);
  await refused([[[1, 'a']]], /no number/);
  await refused([[[1, Infinity]]], /infinite/);
  await refused([[]], /empty/);
});

test('typed target columns are numbers of 64 bits with the values of the user', { skip }, async () => {
  const x = [[1], [2]], a = Float32Array.of(0.1, 2), b = Float64Array.of(1 + 1e-10, 2);
  for (const [one, other] of [[a, b], [a, a]]) {
    const { y } = (await recordOf(x, { a: one, b: other })).dataset;
    assert.deepEqual([y.dtype, y.values], ['float64', [[one[0], other[0]], [2, 2]]]);
  }
  const block = { data: Float64Array.of(2 ** 62, 2), rows: 2, cols: 1 };
  assert.deepEqual((await recordOf(x, block)).dataset.y.values, [2 ** 62, 2]);
});

test('a record has the missing values, the classes, the names and the wavelengths', { skip }, async () => {
  const { dataset } = await recordOf([[1, NaN], [3, 4]], ['blé', 'orge'], { sample_ids: ['x', 'y'], metadata: { site: ['n', undefined] }, wavelengths: [1100, 1102] });
  const [source] = dataset.sources;
  assert.deepEqual(source.array.values, [[1, null], [3, 4]]);
  assert.deepEqual(source.axis_coordinates, { feature: [1100, 1102] });
  assert.deepEqual([dataset.y.values, dataset.metadata.site], [['blé', 'orge'], ['n', null]]);
  const measured = (await recordOf([[1, 2], [3, 4]], [NaN, 2])).dataset;
  assert.deepEqual([measured.sample_ids, measured.y.values], [['s0', 's1'], [null, 2]]);
});

test('names stay text or whole numbers', { skip }, async () => {
  const X = [[1, 2], [3, 4]];
  assert.deepEqual((await recordOf(X, undefined, { sample_ids: [9007199254740993n, 2] })).dataset.sample_ids, ['9007199254740993', '2']);
  await refused([X, undefined, { sample_ids: [2 ** 53, 2] }], /BigInt/);
  await refused([X, [1, 2], { colour: 1 }], /colour/);
  assert.deepEqual((await recordOf(X, [true, false])).dataset.y.values, [1, 0]);
});

test('IO reads files, and has the rules on groups and partitions', { skip }, async () => {
  const folder = await mkdtemp(join(tmpdir(), 'files-')), table = join(folder, 'wheat.csv');
  try {
    await writeFile(table, '1100,1102,protein\n0.1,0.2,9\n0.3,0.4,10\n0.5,0.6,11\n');
    await writeFile(join(folder, 'X.csv'), 'a;b\n1;2\n3;4\n');
    await writeFile(join(folder, 'y.csv'), 'y\n1\n2\n');
    const { dataset } = await recordOf(table, undefined, { target: 'protein', sample_ids: ['p', 'q', 'r'] });
    assert.deepEqual([dataset.name, dataset.y.values, dataset.sample_ids], ['wheat', [9, 10, 11], ['p', 'q', 'r']]);
    const pair = { train_x: join(folder, 'X.csv'), train_y: join(folder, 'y.csv') };
    assert.deepEqual((await recordOf(pair)).dataset.y.values, [1, 2]);
    assert.deepEqual((await recordOf(JSON.stringify(pair))).dataset.y.values, [1, 2]);
    await refused([join(folder, 'none.csv')], /there is no file/);
  } finally { await rm(folder, { recursive: true }); }
  const X = [[1, 2], [3, 4], [5, 6]], y = [1, 2, 3], said = [], { warn } = console;
  console.warn = (message) => said.push(message);
  try {
    const data = await n4a.dataset(X, y, { groups: ['a', null, null] });
    const { groups } = data.toJSON().dataset;
    assert.equal(groups.values[1], groups.values[2]);
    assert.deepEqual(data.warnings, said);
  } finally { console.warn = warn; }
  assert.match(said.join(), /2 of 3 training rows have no label/);
  const parts = (await recordOf(X, y, { partition: { test: [0], train: [1, 2] } })).dataset;
  assert.deepEqual([parts.partitions.values, parts.y.values], [['test', 'train', 'train'], [1, 2, 3]]);
  const folds = [{ fold_id: 'mine', train_sample_ids: ['s0', 's1'], validation_sample_ids: ['s2'] }];
  assert.deepEqual((await n4a.dataset_summary(await n4a.dataset(X, y, { folds }))).folds, folds);
  await refused([await n4a.dataset(X, y), y], /already holds/);
  assert.equal((await n4a.dataset({ X, y, folds })).record, (await n4a.dataset(X, y, { folds })).record);
});

test('Core gives back every digit, and names in UTF-8', { skip }, async () => {
  const digits = [1 / 3, 1 + 2 ** -52, 2 ** -60, Math.PI * 1e-300], name = 'blé "1"';
  const [back] = await n4a.change_spectra(await n4a.dataset([digits], [1], { sample_ids: [name] }), { kind: 'spectral_offset', severity: 0 });
  const { dataset } = back.toJSON();
  assert.deepEqual([dataset.sources[0].array.values, dataset.sample_ids], [[digits], [name]]);
});

test('a call names its rows, and no number of them is in its text', { skip }, async () => {
  const X = [[1.25, 2], [3, 4]], request = new Request(), data = await n4a.dataset(X, [1, 2]);
  await addDataset(request, data);
  await addDataset(request, data);
  assert.equal(request.text, '{"dataset":{"frame":0}}');
  const [first] = await request.made(), [again] = await request.made();
  assert.equal(first, again);
  const rows = new Request();
  await newRows(rows, { X, metadata: { site: ['n', null] } }, ['a', 'b']);
  assert.equal(rows.text, '{"x":{"frame":0}}');
  // Cells of several kinds have no column of one type.
  const mixed = new Request();
  await newRows(mixed, { X, metadata: { lot: ['a', 2] } });
  assert.deepEqual(JSON.parse(mixed.text), { x: X, metadata: { lot: ['a', 2] } });
  await assert.rejects(newRows(new Request(), { X, metadata: { site: ['n'] } }), /'site' needs one value for each of the 2 samples/);
});

test('a metadata column has one kind of cells: beside a text, each cell is a text', { skip }, async () => {
  const given = { site: ['n', 'n', 's', 's'], lot: ['a', 2, true, null], depth: [1, 2.5, null, 4], dry: [true, null, false, true] };
  const data = await n4a.dataset([[1], [2], [3], [4]], [1, 2, 3, 4], { metadata: given }), lot = ['a', '2', 'True', null];
  assert.deepEqual(data.toJSON().dataset.metadata, { ...given, lot });
  assert.deepEqual(await n4a.metadata(data), { ...given, lot });
  assert.deepEqual((await n4a.rows(data, { lot: '2' })).position, [1]);
});

test('a fold says the number of its cross-validation', { skip }, async () => {
  const X = [[1], [2], [3], [4]], y = [1, 2, 3, 4], sides = [['s0', 's1'], ['s2', 's3'], ['s0', 's2'], ['s1', 's3']];
  const folds = sides.map((validation_sample_ids, at) => ({
    fold_id: `f${at}`, train_sample_ids: ['s0', 's1', 's2', 's3'].filter((id) => !validation_sample_ids.includes(id)), validation_sample_ids,
    ...at > 1 && { metadata: { repetition: 1 } },
  }));
  for (const data of [await n4a.dataset(X, y, { folds }), await n4a.set_folds(await n4a.dataset(X, y), folds), await n4a.dataset(await n4a.dataset(X, y), undefined, { folds })])
    assert.deepEqual((await n4a.dataset_summary(data)).folds, folds);
});

test('a step names its method as a class, and a stack keeps its own', async () => {
  const stack = { method_id: 'models.ensembles.moment_stack', bases: [{ method_id: 'models.regularized.ridge', role: 'regressor' }] };
  assert.deepEqual(JSON.parse(await recipeText(stack)), stack);
  assert.deepEqual(JSON.parse(await recipeText([{ method_id: 'models.regularized.ridge', params: { alpha: 1 } }])), [{ class: 'n4m:models.regularized.ridge', params: { alpha: 1 } }]);
});

test('positions index the original blocks and edits keep their precision', { skip }, async () => {
  const block = [[1 / 3, 1e17], [Math.PI, 1e-300]];
  const data = await n4a.dataset(block, [1.2, 2.3], { metadata: { site: ['A', 'B'] } });
  const marked = await n4a.set_tag(data, 'checked', ['s1'], true);
  const { position } = await n4a.rows(marked, { checked: true });
  assert.deepEqual(position, [1]);
  assert.deepEqual(await n4a.x(marked, { checked: true }), position.map((i) => block[i]));
  assert.deepEqual(await n4a.x_rows(marked, ['s1', 's0']), [block[1], block[0]]);
  assert.deepEqual(marked.toJSON().dataset.sources[0].array.values, block);
  await assert.rejects(async () => n4a.rows(await n4a.remove_tag(marked, 'checked'), { checked: true }), /checked/);
});

test('renaming keeps the folds, source order and integer sample names', { skip }, async () => {
  const sample_ids = [9007199254740993n, 2];
  const folds = [{ fold_id: 'pair', train_sample_ids: [String(sample_ids[0])], validation_sample_ids: ['2'] }];
  const first = await n4a.dataset({ A: [[1], [2]], B: [[11], [12]] }, [1, 2], { sample_ids, folds });
  const named = await n4a.dataset(first, undefined, { name: 'new' });
  assert.equal(named.toJSON().dataset.name, 'new');
  assert.deepEqual((await n4a.dataset_summary(named)).folds, folds);
  assert.deepEqual(await n4a.x_rows(named, sample_ids), [[1, 11], [2, 12]]);
  const more = await n4a.add_samples(named, { B: [[13]], A: [[3]] });
  const copy = await n4a.augment_samples(more, { B: [[14]], A: [[4]] }, 'noise', { sample: sample_ids[0] });
  assert.deepEqual((await n4a.x(copy)).slice(-2), [[3, 13], [4, 14]]);
});
