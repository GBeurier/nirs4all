// Numbers, names, missing values and shapes on their way to Core.
import assert from 'node:assert/strict';
import test from 'node:test';
import * as n4a from '../src/index.js';
import { exactJson, parseExact } from '../src/json.js';
import { recipeText } from '../src/recipe.js';

const recordOf = async (...given) => (await n4a.dataset(...given)).toJSON();
const refused = (given, message) => assert.rejects(n4a.dataset(...given), message);

test('no number loses a digit', () => {
  const special = [0, Number.MIN_VALUE, Number.MAX_VALUE, Math.PI, 1 / 3, 0.1, 2 ** 53, 1e-300];
  assert.deepEqual(JSON.parse(exactJson(special)), special);
  assert.equal(exactJson(parseExact('[18446744073709551615,9007199254740993,1.5]')), '[18446744073709551615,9007199254740993,1.5]');
  assert.throws(() => exactJson(2 ** 60, true), /Unsafe integer/);
  assert.throws(() => exactJson([Infinity]), /finite/);
});

test('rows come from lists, typed arrays and one block', async () => {
  const lists = (await n4a.dataset([[1, 2], [3, 4]])).record;
  assert.equal((await n4a.dataset([Float32Array.of(1, 2), Float64Array.of(3, 4)])).record, lists);
  assert.equal((await n4a.dataset({ data: Float64Array.of(1, 2, 3, 4), rows: 2, cols: 2 })).record, lists);
  assert.equal((await n4a.dataset([[1n, 2], [3, 4]])).record, lists);
  await refused([[[1, 2], [3]]], /same length/);
  await refused([[[1, 'a']]], /no number/);
  await refused([[[1, Infinity]]], /infinite/);
  await refused([[]], /no rows/);
});

test('a record has the missing values, the classes, the names and the wavelengths', async () => {
  const { dataset } = await recordOf([[1, NaN], [3, 4]], ['blé', 'orge'], { sampleIds: ['x', 'y'], metadata: { site: ['n', undefined] }, wavelengths: [1100, 1102] });
  const [source] = dataset.sources;
  assert.deepEqual(source.array.values, [[1, null], [3, 4]]);
  assert.deepEqual(source.axis_coordinates, { feature: [1100, 1102] });
  assert.deepEqual([dataset.task_type, dataset.y.values, dataset.metadata.site], ['classification', ['blé', 'orge'], ['n', null]]);
  const measured = (await recordOf([[1, 2], [3, 4]], [NaN, 2])).dataset;
  assert.deepEqual([measured.sample_ids, measured.target_mask.values], [['s0', 's1'], [false, true]]);
  assert.equal(measured.task_type, undefined);
});

test('names stay text or whole numbers', async () => {
  const X = [[1, 2], [3, 4]];
  assert.deepEqual((await recordOf(X, undefined, { sampleIds: [9007199254740993n, 2] })).dataset.sample_ids, ['9007199254740993', '2']);
  await refused([X, [1, 2, 3]], /3 values for 2 rows/);
  await refused([X, [1, 2], { sampleIds: ['a'] }], /1 names for 2 rows/);
  await refused([X, [1, 2], { sampleIds: [1.5, 2] }], /whole numbers/);
  await refused([X, [1, 2], { sampleIds: ['a', 'a'] }], /different/);
  await refused([X, [1, 2], { groups: ['a'] }], /groups/);
  await refused([X, [1, 2], { colour: 1 }], /colour/);
  await refused([X, [1, 'a']], /mixes/);
});

test('Core gives back every digit, and names in UTF-8', { skip: !process.env.NIRS4ALL_CORE_CLI && 'needs NIRS4ALL_CORE_CLI, the program of Core' }, async () => {
  const digits = [1 / 3, 1 + 2 ** -52, 2 ** -60, Math.PI * 1e-300], name = 'blé "1"';
  const [back] = await n4a.changeSpectra(await n4a.dataset([digits], [1], { sampleIds: [name] }), { kind: 'spectral_offset', severity: 0 });
  const { dataset } = JSON.parse(back);
  assert.deepEqual([dataset.sources[0].array.values, dataset.sample_ids], [[digits], [name]]);
});

test('a step names its method as a class, and a stack keeps its own', async () => {
  const stack = { method_id: 'models.ensembles.moment_stack', bases: [{ method_id: 'models.regularized.ridge', role: 'regressor' }] };
  assert.deepEqual(JSON.parse(await recipeText(stack)), stack);
  assert.deepEqual(JSON.parse(await recipeText([{ method_id: 'models.regularized.ridge', params: { alpha: 1 } }])), [{ class: 'n4m:models.regularized.ridge', params: { alpha: 1 } }]);
});
