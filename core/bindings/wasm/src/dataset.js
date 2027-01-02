// The values of a user as JSON. IO makes the record of a dataset, nirs4all.dataset.v1, from them or from files.
import { answered, exactJson, isAnswer, list, object, optional, textOf, tokens } from './json.js';
import { load_core_native } from './native.js';
import { ask, call, isPath, onPage, warned } from './core.js';

/** The options of a function. An unknown name is refused, so that no misspelled one is lost. */
export function check_options(given, known) {
  const unknown = Object.keys(given ?? {}).filter((name) => !known.includes(name));
  if (unknown.length) throw new TypeError(`Unknown option ${unknown.join(', ')}: the options are ${known.join(', ')}`);
  return given ?? {};
}

export const isList = (value) => Array.isArray(value) || ArrayBuffer.isView(value);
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
    return Array.from(row, (value, i) => number(value, X.columns ? `${what} column ${X.columns[i]}` : what));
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

/** Preserve the cells of each column, including typed arrays. */
export function targets(y, { task_type, target_names }) {
  if (y === undefined || y === null) return { task_type };
  const named = !isTable(y), rows = isBlock(y) ? matrix(y, 'y') : y;
  if (!named && rows.some((row) => isList(row) !== isList(rows[0]) || isList(row) && row.length !== rows[0].length)) {
    throw new TypeError('Every row of y needs the same number of columns');
  }
  const lists = named ? Object.values(y) : isList(rows[0]) ? Array.from(rows[0], (_, column) => Array.from(rows, (row) => row[column])) : [rows];
  const arrays = named ? lists : isBlock(y) ? [y.data ?? y.values] : isList(y[0]) ? y : [y];
  const cell = (v) => typeof v === 'string' || typeof v === 'boolean' ? v : number(v, 'y');
  return {
    targets: isBlock(y) ? lists : lists.map((column) => Array.from(column, cell)),
    target_dtype: arrays.every((array) => array instanceof Float32Array) ? 'float32' : undefined,
    target_names: target_names ?? (named ? Object.keys(y) : y.columns?.map(String)), task_type,
  };
}

/** Row values and their headings, also for an object of columns. */
export function targetRows(table, key) {
  const { targets: columns, target_names } = targets(table, {});
  if (!columns.length && isList(table)) return { rows: Array.from(table, () => []) };
  if (columns.some(column => column.length !== columns[0].length)) {
    throw new TypeError(`${key} columns need the same length, got ${columns.map(column => column.length).join(', ')}`);
  }
  return { rows: Array.from(columns[0] ?? [], (_, i) => columns.map(column => column[i])), columns: target_names };
}

function sourcesOf(X, { wavelengths, unit, feature_names }) {
  if (!isTable(X) && Object.values(X).every(column => isList(column) && !isList(column[0]))) {
    const names = Object.keys(X), values = Object.values(X);
    X = Array.from(values[0], (_, i) => values.map(column => column[i]));
    X.columns = names;
  }
  const entries = isTable(X) ? [[undefined, X]] : Object.entries(X);
  return {
    matrices: entries.map(([, source]) => matrix(source)),
    sources: entries.map(([name, source]) => ({ name, columns: source.columns })), wavelengths, unit, feature_names,
  };
}

/** What `dataset` gives. `toJSON` is its record, and `beside` has the other members of a run. */
export class Dataset {
  constructor(text, beside, view, matrices, operands, edit, warnings = []) {
    for (const [name, value] of Object.entries({ beside, view, matrices, operands, edit, warnings })) Object.defineProperty(this, name, { value });
    // A run can use the record as written. For questions and edits, IO aligns its matrices once.
    let opened;
    Object.defineProperty(this, 'editable', { get: () => view ? this : (opened ??= readDataset({ input: text, editable: 'true' })) });
    Object.defineProperty(this, 'record', { get() {
      if (edit?.error) throw new Error(edit.error);
      if (text === undefined) {
        const record = tokens(edit.record);
        record.dataset.sources.forEach((source, i) => {
          source.array.values = edit.rows ? edit.rows.map((row) => matrices[i][row]) : matrices[i];
        });
        text = exactJson(record);
      }
      return text;
    } });
  }
  toJSON() { return answered(this.record); }
}

const NAMES = ['sample_ids', 'metadata', 'groups', 'repetition', 'independent_unit_ids', 'partition', 'wavelengths', 'unit', 'feature_names', 'target_names',
  'task_type', 'folds', 'aggregate', 'operands', 'target', 'name', 'files'];
const HELD = ['sample_ids', 'metadata', 'groups', 'independent_unit_ids', 'partition', 'target', 'files', 'wavelengths', 'unit', 'feature_names', 'target_names'];
const BESIDE = ['folds', 'operands', 'aggregate', 'repetition', 'row_numbers'];
// The arguments of `dataset` in one object.
const inOneObject = (value) => Boolean(value) && !(value instanceof Dataset) && !isList(value) && value.X !== undefined;
const isRecord = (value) => typeof value?.schema === 'string' && value.dataset !== undefined;

// The text of a record: the record itself, its JSON text, or a dataset of nirs4all-io.
function recordText(X) {
  if (typeof X === 'string') return /^\s*\{.*"nirs4all\.dataset\.v\d+"/s.test(X) ? X : undefined;
  if (typeof X?.toJSON === 'function') X = X.toJSON();
  return isRecord(X) ? (isAnswer(X) ? textOf(X) : exactJson(X, true)) : undefined;
}

const isFile = value => typeof value?.name === 'string' && (value.bytes instanceof Uint8Array || typeof value.arrayBuffer === 'function');

// What IO reads: one path or several, or a configuration, as an object or as its JSON text. `undefined` for arrays.
function files(X) {
  if (typeof X === 'string') return isPath(X) ? exactJson(X) : X;
  if (isList(X) ? typeof X[0] === 'string' : X && !isBlock(X) && !Object.values(X).every(isMatrix)) return exactJson(X);
}

/** The rows of a run: spectra `X`, the target `y` and what else is known of the samples. Or the files that hold
 * them, which IO reads. IO has the rules on names, targets, groups, partitions and folds. */
export async function dataset(X, y, options) {
  if (arguments.length === 1 && inOneObject(X)) return asDataset(X);
  const o = check_options(options, NAMES), { folds, operands, aggregate, repetition } = o;
  const held = X instanceof Dataset ? undefined : recordText(X);
  if (X instanceof Dataset || held !== undefined) {
    if ((y ?? undefined) !== undefined || HELD.some((name) => o[name] !== undefined)) throw new TypeError('This dataset already holds its target, its names, its partitions and its metadata');
    if (X instanceof Dataset && !Object.keys(o).length) return X;
    if (X.view) {
      const fields = { name: o.name, task_type: o.task_type, folds, aggregate, repetition };
      return asDataset(await change(X, 'declare', fields, undefined, optional(operands)));
    }
    const beside = { ...X.beside };
    for (const key of BESIDE) if (o[key] !== undefined) beside[key] = optional(o[key]);
    return new Dataset(held ?? X.record, beside, undefined, undefined, beside.operands);
  }
  const direct = isFile(X) || Array.isArray(X) && isFile(X[0]);
  const supplied = direct ? [X].flat().concat(o.files ?? []) : o.files;
  const tables = [];
  if (!direct && X && !isTable(X) && typeof X === 'object') {
    X = { ...X };
    for (const [key, table] of Object.entries(X)) {
      if (!/^(?:(?:train|val|test)_(?:x|y|groups?|m|(sample)?meta(?:data)?)|metadata)$/.test(key) || !table || typeof table !== 'object') continue;
      if (isList(table) && (typeof table[0] === 'string' || table[0]?.input !== undefined)) continue;
      if (!isTable(table) && !Object.values(table).every(isList)) continue;
      X[key] = `<${key}>`;
      tables.push({ name: X[key], ...targetRows(table, key) });
    }
  }
  const input = direct ? exactJson(Array.isArray(X) ? X.map(file => file.name) : X.name) : files(X);
  const { matrices, ...sources } = input ? { wavelengths: o.wavelengths, unit: o.unit, feature_names: o.feature_names } : sourcesOf(X, o);
  if (supplied && (!onPage() || !input)) throw new TypeError('Give files with a dataset configuration on a page');
  const rows = {
    name: o.name ?? (input ? undefined : 'dataset'), ...sources, sample_ids: o.sample_ids, ...targets(y, o),
    metadata: o.metadata && columns(o.metadata), groups: isList(o.groups) ? cells(o.groups) : o.groups, repetition, independent_unit_ids: o.independent_unit_ids,
    partitions: typeof o.partition === 'string' ? [o.partition] : o.partition, folds, aggregate,
  };
  return readDataset({ input, tables: tables.length ? optional(tables) : undefined, target: optional(o.target), rows: exactJson(rows, true), editable: 'true' }, matrices, optional(operands), { supplied });
}

async function readDataset(request, matrices, operands, { view, supplied, said = [] } = {}) {
  const fields = { ...request, matrices: optional(matrices), operands };
  let text;
  if (supplied) {
    const bytes = await Promise.all(supplied.map(async file => {
      if (!isFile(file)) throw new TypeError('Give a File or { name, bytes } with a Uint8Array');
      return file.bytes instanceof Uint8Array ? file.bytes : new Uint8Array(await file.arrayBuffer());
    }));
    text = (await load_core_native()).dataset_files(object(fields), supplied.map(file => file.name), bytes);
  } else {
    ({ text } = await ask('dataset', fields));
  }
  const answer = tokens(text), beside = BESIDE.filter((name) => answer[name] !== undefined).map((name) => [name, exactJson(answer[name])]);
  warned(answer);
  const order = answer.order?.map((row) => Number(row.rawJSON));
  const sources = order && matrices ? matrices.map((block) => order.map((i) => block[i])) : matrices;
  return new Dataset(exactJson(answer.dataset), Object.fromEntries(beside), answer.view ?? view, sources, operands, undefined, said.concat(answer.warnings ?? []));
}

/** What a user gives as one dataset: a result of `dataset`, its arguments in an object, or its first argument. */
export async function asDataset(value) {
  if (value instanceof Dataset) {
    if (!value.edit) return value;
    return readDataset({ rows: await query(value, 'dataset_declared') }, value.matrices, value.operands, { view: value.view, said: value.warnings });
  }
  if (inOneObject(value)) {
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

/** New rows, without a target: a matrix, `{ X, sample_ids, metadata }`, or a dataset. The numbers of a matrix, `x`, stand
 * beside the other members of the request. */
export async function newRows(data, ids) {
  const given = isMatrix(data) ? { X: data } : data;
  if (ids != null && (given?.sample_ids != null || !isMatrix(given?.X) || given.X.columns))
    return { request: { dataset: await datasetText(data), sample_ids: list(ids) } };
  if (!given || !isMatrix(given.X) || given.X.columns || !Object.keys(given).every((name) => ['X', 'sample_ids', 'metadata'].includes(name))) return { request: { dataset: await datasetText(data) } };
  const X = matrix(given.X);
  return {
    x: X, request: {
      sample_ids: (ids ?? given.sample_ids) && list(namesOf(ids ?? given.sample_ids, 'sample_ids', X.length)),
      metadata: given.metadata && optional(columns(given.metadata)),
    },
  };
}

/** Rows with their predictions, for a calibration. */
export function predictedRows(y_pred, sample_ids, y_true, { unit_ids, origin_ids, groups, augmented, row_identity, target_names }) {
  const predicted = targetRows(y_pred, 'y_pred'), rows = matrix(predicted.rows, 'y_pred');
  if (rows.some(row => row.includes(null))) throw new TypeError('y_pred has a missing value');
  const named = (ids, what) => (ids?.length ? list(namesOf(ids, what)) : undefined);
  const truth = y_true == null ? {} : targetRows(y_true, 'y_true');
  return object({
    sample_ids: named(sample_ids, 'sample_ids'), predictions: exactJson(rows), unit_ids: named(unit_ids, 'unit_ids'), origin_ids: named(origin_ids, 'origin_ids'),
    prediction_names: optional(target_names ?? predicted.columns), truth_names: optional(truth.columns),
    truth: optional(truth.rows), augmented: augmented && list(Array.from(augmented, Boolean)), groups: groups && optional(columns(groups)),
    row_identity: optional(row_identity),
  });
}

async function query(data, name, options = {}) {
  const { answer } = await call(name, { view: optional((await data.editable).view), options: optional(options) });
  return answer;
}

function blocks(data) {
  return data.matrices ?? data.toJSON().dataset.sources.map((source) => source.array.values);
}

async function change(data, name, options, more, operands = data.operands) {
  if (more) {
    const { matrices, ...sources } = more;
    options = { ...options, ...sources, shapes: matrices.map((m) => [m.length, m[0]?.length ?? 0]) };
  }
  data = await data.editable;
  const result = await call(name, { view: optional(data.view), options: optional(options), record: 'true' });
  const { warnings } = warned({ warnings: [result.warning, result.earlier].filter(Boolean) });
  const old = blocks(data);
  const matrices = more ? result.order.map(({ source, columns }, i) => {
    const rows = more.matrices[source];
    return old[i].concat(columns ? rows.map((row) => columns.map((j) => row[j])) : rows);
  }) : old;
  return new Dataset(undefined, {}, result.view, matrices, operands, result, warnings);
}

const selection = (selector, include_augmented) => ({ selector, include_augmented });

/** The positions, sample ids, partitions, origins and augmentations of matching rows. */
export const rows = (data, selector, include_augmented = true) => query(data, 'rows', selection(selector, include_augmented));
export const dataset_summary = (data) => query(data, 'dataset_summary');
export const bands = (data, unit, src = 0) => query(data, 'bands', { unit, src });
export const y = (data, selector, include_augmented = true) => query(data, 'y', selection(selector, include_augmented));
export const metadata = (data, selector, include_augmented = true) => query(data, 'metadata', selection(selector, include_augmented));
export const metadata_numeric = (data, column, selector, method = 'label', include_augmented = true) =>
  query(data, 'metadata_numeric', { column, method, ...selection(selector, include_augmented) });
export const get_tag = (data, name, selector) => query(data, 'get_tag', { name, selector });

/** Join sources side by side, in the order in which the user gave them. */
export async function x(data, selector, include_augmented = true) {
  return spectra(data, (await rows(data, selector, include_augmented)).position);
}

/** Spectra in the requested order, with a copy identified by its own id. */
export async function x_rows(data, sample_ids) {
  return spectra(data, await query(data, 'dataset_places', { sample: sample_ids }));
}

async function spectra(data, position) {
  const sources = blocks(await data.editable);
  return position.map((i) => {
    const row = [];
    for (const source of sources) for (const v of source[i]) row.push(v?.rawJSON === undefined ? v : Number(v.rawJSON));
    return row;
  });
}

export const set_tag = (data, name, sample_ids, values) => change(data, 'set_tag', { name, sample: sample_ids, values });
export const remove_tag = (data, name) => change(data, 'remove_tag', { name });
export const set_folds = (data, folds) => change(data, 'set_folds', { folds });
export const declare = (data, settings) => change(data, 'declare', settings);
export const add_metadata = (data, metadata) => change(data, 'add_metadata', { columns: columns(metadata) });
export const add_metadata_column = (data, column, values) => change(data, 'add_metadata_column', { column, values: cells(values) });
export const update_metadata = (data, column, values, selector, include_augmented = true) =>
  change(data, 'update_metadata', { column, values: cells(values), ...selection(selector, include_augmented) });
export const add_targets = (data, values) => {
  const { targets: columns, target_names } = targets(values, {});
  return change(data, 'add_targets', { columns, target_names });
};
export const add_samples = (data, X, indexes = {}, bands = {}) =>
  change(data, 'add_samples', indexes, sourcesOf(X, bands));
export const augment_samples = (data, X, augmentation, selector, count = 1) =>
  change(data, 'augment_samples', { augmentation, selector, count }, sourcesOf(X, {}));

/** The declared signal or the signal detected by Methods on the training spectra. */
export async function signal_type(data, src = 0, redetect = false) {
  const info = await query(data, 'dataset_signal_info', { src, redetect });
  if (!info.detect) return info.signal;
  const source = blocks(await data.editable)[src], values = new DataView(new ArrayBuffer(info.position.length * info.cols * 8));
  let offset = 0;
  for (const i of info.position) for (const cell of source[i]) {
    values.setFloat64(offset, cell === null ? NaN : Number(cell?.rawJSON ?? cell), true);
    offset += 8;
  }
  const answer = await call('dataset-signal', exactJson(info), { matrix: new Uint8Array(values.buffer) });
  return answer.signal;
}
