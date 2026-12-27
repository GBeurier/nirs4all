// The values of a user as JSON. IO makes the record of a dataset, nirs4all.dataset.v1, from them or from files.
import { answered, exactJson, isAnswer, list, object, optional, textOf, tokens } from './json.js';
import { ask, isPath, needsNode, warned } from './core.js';

/** The options of a function. An unknown name is refused, so that no misspelled one is lost. */
export function options(given, known) {
  const unknown = Object.keys(given ?? {}).filter((name) => !known.includes(name));
  if (unknown.length) throw new TypeError(`Unknown option ${unknown.join(', ')}: the options are ${known.join(', ')}`);
  return given ?? {};
}

const isList = (value) => Array.isArray(value) || ArrayBuffer.isView(value);
const isBlock = (value) => Boolean(value && isList(value.data ?? value.values) && value.rows !== undefined);
const isTable = (value) => isList(value) || isBlock(value);
const isMatrix = (value) => isBlock(value) || isList(value) && isList(value[0]);

/** The rows of a matrix: a list of rows, or `{ data, rows, cols }`, row after row. `NaN` is a missing value. */
export function matrix(X, what = 'X') {
  let rows = X;
  if (!isList(X)) {
    const data = X?.data ?? X?.values;
    if (!isBlock(X) || data.length !== X.rows * X.cols) throw new TypeError(`${what} must be a list of rows, or { data, rows, cols }`);
    rows = Array.from({ length: X.rows }, (_, row) => data.slice(row * X.cols, (row + 1) * X.cols));
  }
  return Array.from(rows, (row) => {
    if (!isList(row)) throw new TypeError(`${what} must be a list of rows: for one sample, write [values]`);
    return Array.from(row, (value) => number(value, what));
  });
}

function number(value, what) {
  if (value === null || value === undefined || Number.isNaN(value)) return null;
  if (typeof value === 'bigint' && BigInt(Number(value)) === value) value = Number(value);
  if (typeof value !== 'number') throw new TypeError(`${what} has ${typeof value === 'bigint' ? 'an integer that a double rounds' : JSON.stringify(value) ?? String(value)}, which is no number`);
  if (!Number.isFinite(value)) throw new TypeError(`${what} has an infinite value: write NaN for a missing one`);
  // A large measured value has an exponent, so that no reader takes it for an exact integer.
  return Number.isInteger(value) && !Number.isSafeInteger(value) ? JSON.rawJSON(value.toExponential()) : value;
}

/** Names of rows or of columns: text, or whole numbers. `count` is the number of rows, when it is known. */
export function namesOf(ids, what, count = ids.length) {
  if (ids.length !== count) throw new TypeError(`${what} needs one name for each row: ${ids.length} for ${count} rows`);
  return Array.from(ids, (id) => {
    if (typeof id === 'bigint' || Number.isSafeInteger(id)) return String(id);
    if (typeof id !== 'string') throw new TypeError(`${what} must be text or whole numbers below 2^53`);
    return id;
  });
}

const cells = (values) => Array.from(values, (value) => (value === undefined || Number.isNaN(value) ? null : value));

/** The columns of the metadata: an object with one list for each. */
export const columns = (metadata) => Object.fromEntries(Object.entries(metadata).map(([name, values]) => {
  if (!isList(values)) throw new TypeError(`The metadata column ${name} needs a list with one value for each row`);
  return [name, cells(values)];
}));

/** Numbers are measured values; text and booleans are classes. `null`, `undefined` and `NaN` are missing. */
function targets(y, { taskType, targetNames }) {
  if (y === undefined || y === null) return { task_type: taskType };
  const named = !isTable(y), rows = isBlock(y) ? matrix(y, 'y') : y;
  const lists = named ? Object.values(y) : isList(rows[0]) ? Array.from(rows[0], (_, column) => Array.from(rows, (row) => row[column])) : [rows];
  const given = lists.map(cells), classes = given.flat().some((value) => typeof value === 'string' || typeof value === 'boolean');
  return {
    targets: given.map((column) => column.map((value) => (classes ? value === null ? null : String(value) : number(value, 'y')))),
    target_dtype: [y, y.data ?? y.values, y[0], ...lists].some((list) => list instanceof Float32Array) ? 'float32' : undefined,
    target_names: targetNames ?? (named ? Object.keys(y) : undefined), task_type: taskType ?? (classes ? 'classification' : undefined),
  };
}

// The matrices of the sources, and what the user says of their columns.
function sourcesOf(X, { wavelengths, unit = 'nm', featureNames }) {
  const named = isTable(X) ? { spectra: X } : X, names = Object.keys(named);
  if (wavelengths && featureNames) throw new TypeError('wavelengths and featureNames both describe the columns: give one of them');
  if (names.length > 1 && (wavelengths || featureNames)) throw new TypeError('wavelengths and featureNames describe one source');
  const headers = wavelengths ? Array.from(wavelengths) : featureNames && namesOf(featureNames, 'featureNames');
  return { matrices: Object.values(named).map((source) => matrix(source)), sources: names.map((name) => ({ name, headers, unit: wavelengths && unit })) };
}

/** What `dataset` gives. `toJSON` is its record, and `beside` has the other members of a run. */
export class Dataset {
  constructor(text, beside) { for (const [name, value] of Object.entries({ record: text, beside })) Object.defineProperty(this, name, { value }); }
  toJSON() { return answered(this.record); }
}

const NAMES = ['sampleIds', 'metadata', 'groups', 'repetition', 'independentUnitIds', 'partition', 'wavelengths', 'unit', 'featureNames', 'targetNames',
  'taskType', 'folds', 'aggregate', 'operands', 'target', 'name'];
const HELD = ['sampleIds', 'metadata', 'groups', 'independentUnitIds', 'partition', 'target'];
const BESIDE = ['folds', 'operands', 'aggregate', 'repetition', 'row_numbers'];
const isRecord = (value) => typeof value?.schema === 'string' && value.dataset !== undefined;

// The text of a record: the record itself, its JSON text, or a dataset of nirs4all-io.
function recordText(X) {
  if (typeof X === 'string') return /^\s*\{.*"nirs4all\.dataset\.v\d+"/s.test(X) ? X : undefined;
  if (typeof X?.toJSON === 'function') X = X.toJSON();
  return isRecord(X) ? (isAnswer(X) ? textOf(X) : exactJson(X, true)) : undefined;
}

// What IO reads: one path or several, or a configuration, as an object or as its JSON text. `undefined` for arrays.
function files(X) {
  if (typeof X === 'string') return isPath(X) ? exactJson(X) : X;
  if (isList(X) ? typeof X[0] === 'string' : X && !isBlock(X) && !Object.values(X).every(isMatrix)) return exactJson(X);
}

/** The rows of a run: spectra `X`, the target `y` and what else is known of the samples. Or the files that hold
 * them, which IO reads. IO has the rules on names, targets, groups, partitions and folds. */
export async function dataset(X, y, given) {
  const o = options(given, NAMES), { folds, operands, aggregate, repetition } = o, held = recordText(X);
  if (held !== undefined) {
    if ((y ?? undefined) !== undefined || HELD.some((name) => o[name] !== undefined)) throw new TypeError('This dataset already holds its target, its names, its partitions and its metadata');
    return new Dataset(held, { folds: optional(folds), operands: optional(operands), aggregate: optional(aggregate), repetition: optional(repetition) });
  }
  const input = files(X), { matrices, sources } = input ? {} : sourcesOf(X, o);
  if (input) needsNode('the files of a dataset');
  const rows = {
    name: o.name ?? (input ? undefined : 'dataset'), sources, sample_ids: o.sampleIds && namesOf(o.sampleIds, 'sampleIds', matrices?.[0].length), ...targets(y, o),
    metadata: o.metadata && columns(o.metadata), groups: isList(o.groups) ? cells(o.groups) : o.groups, repetition, independent_unit_ids: o.independentUnitIds,
    partitions: typeof o.partition === 'string' ? [o.partition] : o.partition, folds, aggregate,
  };
  const { text } = await ask('dataset-read', { input, target: optional(o.target), rows: exactJson(rows, true), matrices: optional(matrices), operands: optional(operands) });
  const answer = tokens(text), beside = BESIDE.filter((name) => answer[name] !== undefined).map((name) => [name, exactJson(answer[name])]);
  warned(answer);
  return new Dataset(exactJson(answer.dataset), Object.fromEntries(beside));
}

/** What a user gives as one dataset: a result of `dataset`, its arguments in an object, or its first argument. */
export async function asDataset(value) {
  if (value instanceof Dataset) return value;
  if (value && !isList(value) && value.X !== undefined) {
    const { X, y, ...rest } = value;
    return dataset(X, y, rest);
  }
  return dataset(value);
}
export const datasetText = async (value) => (await asDataset(value)).record;

/** The members of a dataset in the request of a run. */
export async function members(value) {
  const { record: text, beside } = await asDataset(value);
  return { dataset: text, ...beside };
}

/** New rows, without a target: a matrix, `{ X, sampleIds, metadata }`, or a dataset. */
export async function newRows(data) {
  const given = isMatrix(data) ? { X: data } : data;
  if (!given || !isMatrix(given.X) || !Object.keys(given).every((name) => ['X', 'sampleIds', 'metadata'].includes(name))) return { dataset: await datasetText(data) };
  const X = matrix(given.X);
  return {
    x: exactJson(X), sample_ids: given.sampleIds && list(namesOf(given.sampleIds, 'sampleIds', X.length)),
    metadata: given.metadata && optional(columns(given.metadata)),
  };
}

/** Rows with their predictions, for a calibration. */
export function predictedRows(yPred, sampleIds, yTrue, classes, { unitIds, originIds, groups, augmented, rowIdentity }) {
  const table = (values, what) => {
    const rows = matrix(isList(values) && !isList(values[0]) ? Array.from(values, (value) => [value]) : values, what);
    if (rows.some((row) => row.includes(null))) throw new TypeError(`${what} has a missing value`);
    return rows;
  };
  const rows = table(yPred, 'yPred'), n = rows.length, named = (ids, what) => (ids?.length ? list(namesOf(ids, what)) : undefined);
  const truth = yTrue === undefined || yTrue === null ? undefined
    : classes ? Array.from(yTrue, (value) => (isList(value) ? Array.from(value) : [value])) : table(yTrue, 'yTrue');
  if (truth && truth.length !== n) throw new TypeError(`yTrue has ${truth.length} rows for ${n}`);
  return object({
    sample_ids: list(namesOf(sampleIds, 'sampleIds')), predictions: exactJson(rows), unit_ids: named(unitIds, 'unitIds'), origin_ids: named(originIds, 'originIds'),
    truth: optional(truth), augmented: augmented && list(Array.from(augmented, Boolean)), groups: groups && optional(columns(groups)),
    row_identity: optional(rowIdentity),
  });
}
