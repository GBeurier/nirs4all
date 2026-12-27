// The values of a user as the record of a dataset, nirs4all.dataset.v1, which IO checks.
import { answered, exactJson, isAnswer, list, object, optional, textOf } from './json.js';
import { isPath, needsNode } from './core.js';

/** The options of a function. An unknown name is refused, so that no misspelled one is lost. */
export function options(given, known) {
  const unknown = Object.keys(given ?? {}).filter((name) => !known.includes(name));
  if (unknown.length) throw new TypeError(`Unknown option ${unknown.join(', ')}: the options are ${known.join(', ')}`);
  return given ?? {};
}

const isList = (value) => Array.isArray(value) || ArrayBuffer.isView(value);
const isTable = (value) => isList(value) || Boolean(value && isList(value.data ?? value.values) && value.rows !== undefined);

/** The rows of a matrix: a list of rows, or `{ data, rows, cols }`, row after row. `NaN` is a missing value. */
export function matrix(X, what = 'X') {
  let rows = X;
  if (!isList(X)) {
    const data = X?.data ?? X?.values;
    if (!isTable(X) || data.length !== X.rows * X.cols) throw new TypeError(`${what} must be a list of rows, or { data, rows, cols }`);
    rows = Array.from({ length: X.rows }, (_, row) => data.slice(row * X.cols, (row + 1) * X.cols));
  }
  if (!rows.length) throw new TypeError(`${what} has no rows`);
  return Array.from(rows, (row) => {
    if (!isList(row) || row.length !== rows[0].length || !row.length) throw new TypeError(`${what} must have rows of the same length`);
    return Array.from(row, (value) => number(value, what));
  });
}

function number(value, what) {
  if (value === null || Number.isNaN(value)) return null;
  if (typeof value === 'bigint' && BigInt(Number(value)) === value) return Number(value);
  if (typeof value !== 'number') throw new TypeError(`${what} has ${typeof value === 'bigint' ? 'an integer that a double rounds' : JSON.stringify(value) ?? String(value)}, which is no number`);
  if (!Number.isFinite(value)) throw new TypeError(`${what} has an infinite value: write NaN for a missing one`);
  return value;
}

/** Names of rows or of columns: text, or whole numbers. */
export function namesOf(ids, count, what) {
  const names = Array.from(ids, (id) => {
    if (typeof id === 'bigint' || Number.isSafeInteger(id)) return String(id);
    if (typeof id !== 'string') throw new TypeError(`${what} must be text or whole numbers below 2^53`);
    if (!id.trim()) throw new TypeError(`${what} has a row without a name`);
    return id;
  });
  if (names.length !== count) throw new TypeError(`${what} has ${names.length} names for ${count} rows`);
  return names;
}

/** The columns of the metadata: an object with one list for each. */
export function columns(metadata, count) {
  return Object.fromEntries(Object.entries(metadata ?? {}).map(([name, values]) => {
    if (!isList(values) || values.length !== count) throw new TypeError(`The metadata column ${name} needs one value for each of the ${count} rows`);
    return [name, Array.from(values, (value) => (value === undefined || Number.isNaN(value) ? null : value))];
  }));
}

const word = (value) => (value === null ? '' : String(value));
const wide = (names) => `<U${Math.max(1, ...names.map((name) => name.length))}`;
const array = (dtype, shape, values) => ({ dtype, shape, values });

/** Numbers are measured values; text and booleans are classes. `null`, `undefined` and `NaN` are missing. */
function targets(y, n, { taskType, targetNames }) {
  if (y === undefined || y === null) return { y: null, target_names: [], task_type: taskType };
  let rows, names = targetNames;
  if (isList(y)) rows = Array.from(y, (row) => (isList(row) ? Array.from(row) : [row]));
  else if (isTable(y)) rows = matrix(y, 'y');
  else {
    names ??= Object.keys(y);
    rows = Array.from({ length: n }, (_, row) => Object.values(y).map((column) => column[row]));
  }
  if (rows.length !== n) throw new TypeError(`y has ${rows.length} values for ${n} rows`);
  const width = rows[0].length, cells = rows.flat(), missing = (value) => value === null || value === undefined || value === '' || Number.isNaN(value);
  if (rows.some((row) => row.length !== width)) throw new TypeError('y must have rows of the same length');
  const known = cells.map((value) => !missing(value)), given = cells.filter((_, place) => known[place]);
  const classes = given.some((value) => typeof value === 'string' || typeof value === 'boolean');
  if (classes && given.some((value) => typeof value !== 'string' && typeof value !== 'boolean')) throw new TypeError('y mixes numbers with text');
  if (!classes && taskType === 'classification' && !given.every((value) => Number.isSafeInteger(Number(value))))
    throw new TypeError('The classes in y must be whole numbers, or text');
  const written = cells.map((value, place) => {
    const one = known[place] ? value : given[0] ?? 0;
    return classes ? String(one) : number(one, 'y');
  });
  const table = (values) => (width === 1 ? values : rows.map((_, row) => values.slice(row * width, (row + 1) * width)));
  const shape = width === 1 ? [n] : [n, width], dtype = classes ? wide(written) : taskType === 'classification' ? 'int64' : 'float64';
  return {
    y: array(dtype, shape, table(written)), target_mask: known.every(Boolean) ? undefined : array('bool', shape, table(known)),
    target_names: names ?? (width === 1 ? ['y'] : Array.from({ length: width }, (_, place) => `y${place}`)),
    task_type: taskType ?? (classes ? 'classification' : undefined),
  };
}

/** The record of some matrices. `o` has the options of `dataset`. */
function record(X, y, o) {
  const sources = Object.entries(isTable(X) ? { spectra: X } : X).map(([name, source]) => [name, matrix(source)]);
  const n = sources[0]?.[1].length, metadata = columns(o.metadata, n);
  if (!sources.length || sources.some(([, rows]) => rows.length !== n)) throw new TypeError('All sources must have the same rows');
  const column = (name) => {
    if (!Object.hasOwn(metadata, name)) throw new TypeError(`There is no metadata column ${name}`);
    return metadata[name].map(word);
  };
  const different = (names) => names.every(Boolean) && new Set(names).size === n;
  let ids = Array.from({ length: n }, (_, row) => `s${row}`);
  if (o.sampleIds) {
    ids = namesOf(o.sampleIds, n, 'sampleIds');
    if (!different(ids)) throw new TypeError('sampleIds must be different names');
  } else if (metadata.sample_id && different(column('sample_id'))) {
    ids = column('sample_id');
    if (!o.repetition) delete metadata.sample_id;
  }
  const origins = o.repetition ? column(o.repetition).map((name, row) => name || `${ids[row]} without a name`) : ids;
  let groups = null;
  if (o.groups) {
    const names = typeof o.groups === 'string' ? column(o.groups) : Array.from(o.groups, (value) => word(value ?? null));
    if (names.length !== n || !names.every(Boolean)) throw new TypeError(`groups needs one group for each of the ${n} rows`);
    groups = array(wide(names), [n], names);
  }
  const { partition = 'train' } = o, parts = typeof partition === 'string' ? Array(n).fill(partition) : Array.from(partition);
  if (parts.length !== n) throw new TypeError(`partition needs one value, or one for each of the ${n} rows`);
  if (sources.length > 1 && (o.wavelengths || o.featureNames)) throw new TypeError('wavelengths and featureNames describe one source');
  const blocks = sources.map(([name, rows]) => {
    const width = rows[0].length;
    if (o.wavelengths && o.wavelengths.length !== width) throw new TypeError(`wavelengths has ${o.wavelengths.length} positions for ${width} columns`);
    return {
      name, sample_ids: ids, representation_id: 'tabular_numeric', axes: ['sample', 'feature'],
      feature_names: o.featureNames ? namesOf(o.featureNames, width, 'featureNames') : null,
      axis_units: o.wavelengths ? { feature: o.unit ?? 'nm' } : {}, axis_coordinates: o.wavelengths ? { feature: Array.from(o.wavelengths) } : {},
      array: array('float64', [n, width], rows),
    };
  });
  return exactJson({
    schema: 'nirs4all.dataset.v1', schema_version: 1, origin_ids: origins, fold_ids: Array(n).fill(null),
    dataset: {
      schema: 'nirs4all.multimodal-dataset', schema_version: 1, name: o.name ?? 'dataset', sample_ids: ids, sources: blocks, groups,
      partitions: array('<U7', [n], parts), metadata: Object.keys(metadata).length ? metadata : undefined, ...targets(y, n, o),
    },
  }, true);
}

/** What `dataset` gives. `toJSON` is its record. */
export class Dataset {
  constructor(text, more) { Object.assign(this, more); Object.defineProperty(this, 'record', { value: text }); }
  toJSON() { return answered(this.record); }
}

const NAMES = ['sampleIds', 'metadata', 'groups', 'repetition', 'partition', 'wavelengths', 'unit', 'featureNames', 'targetNames', 'taskType',
  'folds', 'aggregate', 'operands', 'name'];
const isRecord = (value) => typeof value?.schema === 'string' && value.dataset !== undefined;

// The text of a dataset that is one already: a record, its JSON text, its file, or a dataset of nirs4all-io.
async function known(X) {
  if (typeof X === 'string') {
    if (!isPath(X)) return X;
    needsNode('a dataset file');
    const text = await (await import('node:fs/promises')).readFile(X, 'utf8');
    if (!/"nirs4all\.dataset\.v\d+"/.test(text)) throw new TypeError(`${X} is no record of a dataset. Read its table, and give { X, y }`);
    return text;
  }
  if (typeof X?.toJSON === 'function') X = X.toJSON();
  return isRecord(X) ? (isAnswer(X) ? textOf(X) : exactJson(X, true)) : undefined;
}

/** The rows of a run: spectra `X`, the target `y` and what else is known of the samples. */
export async function dataset(X, y, given) {
  const o = options(given, NAMES), text = await known(X);
  if (text !== undefined && (y !== undefined && y !== null || o.sampleIds || o.metadata || o.groups))
    throw new TypeError('This dataset already holds its target, its names and its metadata');
  const { folds, operands, aggregate, repetition } = o;
  return new Dataset(text ?? record(X, y, o), { folds, operands, aggregate, repetition });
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
  const { record: text, folds, operands, aggregate, repetition } = await asDataset(value);
  return {
    dataset: text, operands: optional(operands), aggregate: optional(aggregate), repetition: optional(repetition),
    folds: optional(folds?.map(({ fold_id, train_sample_ids, validation_sample_ids }) => ({ fold_id, train_sample_ids, validation_sample_ids }))),
  };
}

/** New rows, without a target: a matrix, `{ X, sampleIds, metadata }`, or a dataset. */
export async function newRows(data) {
  const given = isTable(data) ? { X: data } : data;
  if (!given || !isTable(given.X) || !Object.keys(given).every((name) => ['X', 'sampleIds', 'metadata'].includes(name))) return { dataset: await datasetText(data) };
  const X = matrix(given.X), n = X.length;
  return {
    x: exactJson(X), sample_ids: list(given.sampleIds ? namesOf(given.sampleIds, n, 'sampleIds') : X.map((_, row) => `predict:${row + 1}`)),
    metadata: given.metadata && optional(columns(given.metadata, n)),
  };
}

/** Rows with their predictions, for a calibration. */
export function predictedRows(yPred, sampleIds, yTrue, classes, { unitIds, originIds, groups, augmented }) {
  const table = (values, what) => {
    const rows = matrix(isList(values) && !isList(values[0]) ? Array.from(values, (value) => [value]) : values, what);
    if (rows.some((row) => row.includes(null))) throw new TypeError(`${what} has a missing value`);
    return rows;
  };
  const rows = table(yPred, 'yPred'), n = rows.length, named = (ids, what) => (ids?.length ? list(namesOf(ids, n, what)) : undefined);
  const truth = yTrue === undefined || yTrue === null ? undefined
    : classes ? Array.from(yTrue, (value) => (isList(value) ? Array.from(value) : [value])) : table(yTrue, 'yTrue');
  if (truth && truth.length !== n) throw new TypeError(`yTrue has ${truth.length} rows for ${n}`);
  return object({
    sample_ids: list(namesOf(sampleIds, n, 'sampleIds')), predictions: exactJson(rows), unit_ids: named(unitIds, 'unitIds'), origin_ids: named(originIds, 'originIds'),
    truth: optional(truth), augmented: augmented && list(Array.from(augmented, Boolean)), groups: groups && optional(columns(groups, n)),
  });
}
